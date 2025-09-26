import os.path as osp
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast
from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.metrics import compute_accuracy
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler
from clip_w_local import clip
from clip_w_local.simple_tokenizer import SimpleTokenizer as _Tokenizer
import numpy as np
from tqdm import tqdm
from PIL import Image
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from torch.nn import modules

_tokenizer = _Tokenizer()
softmax = nn.Softmax(dim=1).cuda()


def entropy_select_topk(p, top_k, label, num_of_local_feature):
    """
    Extract non-Top-K regions and calculate entropy.
    """
    label_repeat = label.repeat_interleave(num_of_local_feature)
    p = F.softmax(p, dim=-1)
    pred_topk = torch.topk(p, k=top_k, dim=1)[1]
    contains_label = pred_topk.eq(torch.tensor(label_repeat).unsqueeze(1)).any(dim=1)
    selected_p = p[~contains_label]

    if selected_p.shape[0] == 0:
        return torch.tensor([0]).cuda()
    return -torch.mean(torch.sum(selected_p * torch.log(selected_p+1e-5), 1))


def load_clip_to_cpu(cfg):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    model = clip.build_model(state_dict or model.state_dict())
    return model


def OODContrastiveLoss(img_feats, pos_prompts, neg_prompts, labels):

        pos_sim = F.cosine_similarity(img_feats, pos_prompts[labels], dim=-1)
        pos_loss = -pos_sim.mean()

        neg_sim = torch.exp(F.cosine_similarity(
            img_feats.unsqueeze(1),
            neg_prompts.unsqueeze(0),
            dim=-1
        ))  # [B,C]
        neg_loss = torch.log(1 + neg_sim.sum(dim=1)).mean()

        sep_sim = torch.exp(F.cosine_similarity(
            pos_prompts.unsqueeze(1),
            neg_prompts.unsqueeze(0),
            dim=-1
        ))
        sep_loss = torch.log(1 + sep_sim.sum(dim=1)).mean()
        return pos_loss + neg_loss + sep_loss


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x, _, _, _ = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x

class Negative_PromptLearner(nn.Module):
    def __init__(self, classnames, clip_model):
        super().__init__()
        self.classnames = classnames
        self.clip_model = clip_model
        self.dtype = clip_model.dtype

    def forward(self):

        classnames = [name.replace("_", " ") for name in self.classnames]
        neg_prompts = ["a photo of object that is not" + name + "." for name in classnames]

        with torch.no_grad():
            neg_prompts = clip.tokenize(neg_prompts).cuda()
            neg_prompts = self.clip_model.encode_text(neg_prompts)
            neg_prompts /= neg_prompts.norm(dim=-1, keepdim=True)
        return neg_prompts


class PromptLearner(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = cfg.TRAINER.LOCOOP.N_CTX
        ctx_init = cfg.TRAINER.LOCOOP.CTX_INIT
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = cfg.INPUT.SIZE[0]
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        if ctx_init:
            # use given words to initialize context vectors
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]
            prompt_prefix = ctx_init

        else:
            # random initialization
            if cfg.TRAINER.LOCOOP.CSC:
                print("Initializing class-specific contexts")
                ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim, dtype=dtype)
            else:
                print("Initializing a generic context")
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of context words (tokens): {n_ctx}")

        self.ctx = nn.Parameter(ctx_vectors)  # to be optimized

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        self.name_lens = name_lens
        self.class_token_position = cfg.TRAINER.LOCOOP.CLASS_TOKEN_POSITION

    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix

        if self.class_token_position == "end":
            prompts = torch.cat(
                [
                    prefix,  # (n_cls, 1, dim)
                    ctx,     # (n_cls, n_ctx, dim)
                    suffix,  # (n_cls, *, dim)
                ],
                dim=1,
            )

        elif self.class_token_position == "middle":
            half_n_ctx = self.n_ctx // 2
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i_half1 = ctx[i : i + 1, :half_n_ctx, :]
                ctx_i_half2 = ctx[i : i + 1, half_n_ctx:, :]
                prompt = torch.cat(
                    [
                        prefix_i,     # (1, 1, dim)
                        ctx_i_half1,  # (1, n_ctx//2, dim)
                        class_i,      # (1, name_len, dim)
                        ctx_i_half2,  # (1, n_ctx//2, dim)
                        suffix_i,     # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        elif self.class_token_position == "front":
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i = ctx[i : i + 1, :, :]
                prompt = torch.cat(
                    [
                        prefix_i,  # (1, 1, dim)
                        class_i,   # (1, name_len, dim)
                        ctx_i,     # (1, n_ctx, dim)
                        suffix_i,  # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        else:
            raise ValueError

        return prompts


class Frequency_Prompt(nn.Module):
    def __init__(self, feature_size, prompt_alpha, dim):
        super().__init__()
        self.prompt_size = int(feature_size * prompt_alpha) if int(feature_size * prompt_alpha) > 1 else 1
        self.padding_size = (feature_size - self.prompt_size) // 2
        self.init_para = torch.ones((1, dim, self.prompt_size, self.prompt_size))

        self.amp_data_prompt = nn.Parameter(self.init_para, requires_grad=True)
        self.pha_data_prompt = nn.Parameter(self.init_para, requires_grad=True)

    def iFFT(self, amp_src_, pha_src, imgH, imgW):
        real = torch.cos(pha_src) * amp_src_
        imag = torch.sin(pha_src) * amp_src_
        fft_src_ = torch.complex(real=real, imag=imag)

        src_in_trg = torch.fft.ifft2(fft_src_, dim=(-2, -1), s=[imgH, imgW]).real
        return src_in_trg

    def forward(self, x):
        B, C, imgH, imgW = x.shape

        fft = torch.fft.fft2(x.clone(), dim=(-2, -1))

        # extract amplitude and phase of both ffts
        amp_src, pha_src = torch.abs(fft), torch.angle(fft)
        amp_src = torch.fft.fftshift(amp_src)
        pha_src = torch.fft.fftshift(pha_src)

        # obtain the low frequency amplitude part
        amp_prompt = F.pad(self.amp_data_prompt, [self.padding_size, imgH - self.padding_size - self.prompt_size,
                                          self.padding_size, imgW - self.padding_size - self.prompt_size],
                            mode='constant', value=1.0).contiguous()
        pha_prompt = F.pad(self.pha_data_prompt, [self.padding_size, imgH - self.padding_size - self.prompt_size,
                                          self.padding_size, imgW - self.padding_size - self.prompt_size],
                            mode='constant', value=1.0).contiguous()

        amp_src_ = amp_src * amp_prompt
        amp_src_ = torch.fft.ifftshift(amp_src_)

        pha_src_ = pha_src * pha_prompt
        pha_src_ = torch.fft.ifftshift(pha_src_)

        src_in_trg = self.iFFT(amp_src_, pha_src_, imgH, imgW)
        return src_in_trg


class CustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.prompt_learner = PromptLearner(cfg, classnames, clip_model)
        self.Negative_PromptLearner = Negative_PromptLearner(classnames, clip_model)

        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        # self.negative_tokenized_prompts = self.Negative_PromptLearner.tokenized_prompts

        self.frequency_prompt = Frequency_Prompt(feature_size=224, prompt_alpha=1, dim=3)
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype

    def forward(self, image):
        print("hehhhhhhhhhhhhhhh")
        image = self.frequency_prompt(image)

        image_features, local_image_features = self.image_encoder(image.type(self.dtype))

        prompts = self.prompt_learner()
        tokenized_prompts = self.tokenized_prompts
        pos_text_features = self.text_encoder(prompts, tokenized_prompts)

        neg_text_features = self.Negative_PromptLearner()
        # negative_prompts = self.Negative_PromptLearner()
        # negative_tokenized_prompts = self.negative_tokenized_prompts
        # neg_text_features = self.text_encoder(negative_prompts, negative_tokenized_prompts)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        local_image_features = local_image_features / local_image_features.norm(dim=-1, keepdim=True)
        pos_text_features = pos_text_features / pos_text_features.norm(dim=-1, keepdim=True)
        neg_text_features = neg_text_features / neg_text_features.norm(dim=-1, keepdim=True)

        logit_scale = self.logit_scale.exp()
        logits = logit_scale * image_features @ pos_text_features.t()
        logits_local = logit_scale * local_image_features @ pos_text_features.T

        return image_features,local_image_features, image

def get_feature_maps(module, input, output):
    feature_maps = output.detach().cpu().numpy()
    # 对特征图进行处理，例如生成热力图等
    # ...
# 定义一个钩子，用于提取特征图
    hook = module.register_forward_hook(get_feature_maps)


@TRAINER_REGISTRY.register()
class LoCoOp(TrainerX):
    """Local regularized Context Optimization (LoCoOp).
    """

    # def check_cfg(self, cfg):
    #     assert cfg.TRAINER.LOCOOP.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        self.lambda_value = cfg.lambda_value
        self.top_k = cfg.topk

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)

        if cfg.TRAINER.LOCOOP.PREC == "fp32" or cfg.TRAINER.LOCOOP.PREC == "amp":
            # CLIP's default precision is fp16
            clip_model.float()

        print("Building custom CLIP")
        self.model = CustomCLIP(cfg, classnames, clip_model)

        for param in self.model.parameters():
            param.requires_grad = False
        for param in self.model.prompt_learner.parameters():
            param.requires_grad = True
        for param in self.model.frequency_prompt.parameters():
            param.requires_grad = True

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model.prompt_learner, cfg.MODEL.INIT_WEIGHTS)
            load_pretrained_weights(self.model.frequency_prompt, cfg.MODEL.INIT_WEIGHTS)

        self.model = nn.DataParallel(self.model)
        self.model.to(self.device)

        # NOTE: only give prompt_learner to the optimizer
        self.optim = build_optimizer(self.model.module.prompt_learner, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("prompt_learner", self.model.module.prompt_learner, self.optim, self.sched)

        self.optim2 = build_optimizer(self.model.module.frequency_prompt, cfg.OPTIM)
        self.sched2 = build_lr_scheduler(self.optim2, cfg.OPTIM)
        self.register_model("frequency_prompt", self.model.module.frequency_prompt, self.optim2, self.sched2)

        total_params = 0
        total_trainable_params = 0

        for param in self.model.parameters():
            total_params += param.numel()
            if param.requires_grad:
                total_trainable_params += param.numel()

        print(f"Total number of parameters: {total_params}")
        print(f"Total number of trainable parameters: {total_trainable_params}")
        # self.scaler = GradScaler() if cfg.TRAINER.LOCOOP.PREC == "amp" else None

        # device_count = torch.cuda.device_count()
        # if device_count > 1:
        #     print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
        #     self.model = nn.DataParallel(self.model)

    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)

        # prec = self.cfg.TRAINER.LOCOOP.PREC

        # if prec == "amp":
        #     with autocast():
        #         output, output_local = self.model(image)
        #         # calculate CoOp loss
        #         loss_id = F.cross_entropy(output, label)
        #
        #         # calculate OOD regularization loss
        #         batch_size, num_of_local_feature = output_local.shape[0], output_local.shape[1]
        #         output_local = output_local.view(batch_size * num_of_local_feature, -1)
        #         loss_en = - entropy_select_topk(output_local, self.top_k, label, num_of_local_feature)
        #
        #         # calculate total loss for LoCoOp
        #         loss = loss_id + self.lambda_value * loss_en
        #
        #     self.optim.zero_grad()
        #     self.scaler.scale(loss).backward()
        #     self.scaler.step(self.optim)
        #     self.scaler.update()
        # else:

        # output, output_local, loss_contrastive = self.model(image)
        output, output_local, image_features, pos_text_features, neg_text_features = self.model(image)

        # calculate CoOp loss
        loss_id = F.cross_entropy(output, label)

        # calculate OOD regularization loss
        batch_size, num_of_local_feature = output_local.shape[0], output_local.shape[1]
        output_local = output_local.view(batch_size * num_of_local_feature, -1)
        loss_en = - entropy_select_topk(output_local, self.top_k, label, num_of_local_feature)

        loss_contrastive = OODContrastiveLoss(img_feats=image_features,
                                              pos_prompts=pos_text_features,
                                              neg_prompts=neg_text_features,
                                              labels=label)

        # calculate total loss for LoCoOp
        loss = loss_id + self.lambda_value * loss_en + 0.1 * loss_contrastive
        # loss = loss_id + self.lambda_value * loss_en

        self.model_backward_and_update(loss)

        loss_summary = {
            "loss": loss.item(),
            "loss_id": loss_id.item(),
            "loss_en": loss_en.item(),
            "loss_contrastive": loss_contrastive.item(),
            "acc": compute_accuracy(output, label)[0].item(),
        }

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        return loss_summary

    def parse_batch_train(self, batch):
        input = batch["img"]
        label = batch["label"]
        input = input.to(self.device)
        label = label.to(self.device)
        return input, label

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        names = self.get_model_names()

        # By default, the best model is loaded
        model_file = "model-best.pth.tar"

        if epoch is not None:
            # model_file = "model.pth.tar-" + str(epoch)
            model_file = "model_epoch" + str(epoch) + ".pth.tar"

        for name in names:
            model_path = osp.join(directory, name, model_file)

            if not osp.exists(model_path):
                raise FileNotFoundError('Model not found at "{}"'.format(model_path))

            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            epoch = checkpoint["epoch"]

            # Ignore fixed token vectors
            if "token_prefix" in state_dict:
                del state_dict["token_prefix"]

            if "token_suffix" in state_dict:
                del state_dict["token_suffix"]

            print("Loading weights to {} " 'from "{}" (epoch = {})'.format(name, model_path, epoch))
            # set strict=False
            self._models[name].load_state_dict(state_dict, strict=False)

    @torch.no_grad()
    def test(self, split=None):
        """A generic testing pipeline."""
        self.set_model_mode("eval")
        self.evaluator.reset()

        if split is None:
            split = self.cfg.TEST.SPLIT

        if split == "val" and self.val_loader is not None:
            data_loader = self.val_loader
        else:
            split = "test"  # in case val_loader is None
            data_loader = self.test_loader

        print(f"Evaluate on the *{split}* set")

        for batch_idx, batch in enumerate(tqdm(data_loader)):
            input, label = self.parse_batch_test(batch)
            output = self.model_inference(input)
            if len(output) > 1:
                output = output[0]
            self.evaluator.process(output, label)

        results = self.evaluator.evaluate()

        for k, v in results.items():
            tag = f"{split}/{k}"
            self.write_scalar(tag, v, self.epoch)

        return list(results.values())[0]

    @torch.no_grad()
    def test_ood(self, data_loader, T):
        """Test-time OOD detection pipeline."""
        to_np = lambda x: x.data.cpu().numpy()
        concat = lambda x: np.concatenate(x, axis=0)

        self.set_model_mode("eval")
        self.evaluator.reset()

        glmcm_score = []
        mcm_score = []
        for batch_idx, (images, labels, *id_flag) in enumerate(tqdm(data_loader)):
            images = images.cuda()
            # output, output_local = self.model_inference(images)
            output, output_local, image_feature, _, _ = self.model_inference(images)
            feature_maps = image_feature.detach().cpu().numpy()
            #hook = module.register_forward_hook(get_feature_maps)

            output = image_feature

            normalized_feature_maps = (feature_maps - np.min(feature_maps)) / (
                        np.max(feature_maps) - np.min(feature_maps))
            heat_map = plt.imshow(normalized_feature_maps, cmap='viridis')
            plt.show()

            output /= 100.0
            output_local /= 100.0
            smax_global = to_np(F.softmax(output/T, dim=-1))
            smax_local = to_np(F.softmax(output_local/T, dim=-1))
            mcm_global_score = -np.max(smax_global, axis=1)
            mcm_local_score = -np.max(smax_local, axis=(1, 2))
            mcm_score.append(mcm_global_score)
            glmcm_score.append(mcm_global_score+mcm_local_score)

        return concat(mcm_score)[:len(data_loader.dataset)].copy(), concat(glmcm_score)[:len(data_loader.dataset)].copy()

    @torch.no_grad()
    def test_visualize(self, img_path, label):
        """code for visualization results"""
        self.set_model_mode("eval")
        self.evaluator.reset()

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, preprocess = clip.load("ViT-B/16", device=device)

        image = preprocess(Image.open(img_path)).unsqueeze(0).to(device)
        output, output_local, _, _, _ = self.model_inference(image)

        num_regions = output_local.shape[1]
        label = torch.tensor(label).cuda()
        label_repeat = label.repeat_interleave(num_regions)
        output_local = F.softmax(output_local, dim=-1)

        output_local = output_local.view(num_regions, -1)

        # -----top 200--------
        pred_topk = torch.topk(output_local, k=200, dim=1)[1]
        contains_label = pred_topk.eq(torch.tensor(label_repeat).unsqueeze(1)).any(dim=1)
        return contains_label