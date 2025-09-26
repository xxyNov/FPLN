#!/bin/bash

# custom config
TRAINER=LoCoOp

CSC=False
CTP=end

DATA=$1  # /mnt/sda/shijieyu/data/
DATASET=$2  # imagenet
CFG=$3  # vit_b16_ep50

NCTX=16  # 1

T=$4
for SEED in  1; do
  for epoch in 35 40 45 50; do
    MODEL_dir=/home/shijieyu/LoCoOp_text_6_KGLOSS/output/imagenet/LoCoOp/vit_b16_ep50_1shots/nctx16_cscFalse_ctpend/seed${SEED}
    Output_dir=/home/shijieyu/LoCoOp_text_6_KGLOSS/output/imagenet/LoCoOp/vit_b16_ep50_1shots/nctx16_cscFalse_ctpend/seed${SEED}/epoch${epoch}
    python eval_ood_detection.py \
    --root ${DATA} \
    --trainer ${TRAINER} \
    --dataset-config-file configs/datasets/${DATASET}.yaml \
    --config-file configs/trainers/LoCoOp/${CFG}.yaml \
    --output-dir ${Output_dir} \
    --model-dir ${MODEL_dir} \
    --load-epoch ${epoch} \
    --T ${T} \
    TRAINER.LOCOOP.N_CTX ${NCTX} \
    TRAINER.LOCOOP.CSC ${CSC}
  done
done
