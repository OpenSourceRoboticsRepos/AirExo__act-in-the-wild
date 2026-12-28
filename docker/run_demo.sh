#!/bin/bash
# Short run of the authors' two training stages (train.py) with a small network:
# pre-training on in-the-wild frames, then fine-tuning on teleoperated frames.
# A check of the pipeline, not of the paper's results.
set -eo pipefail
HIDDEN=${HIDDEN:-256}; FEEDFORWARD=${FEEDFORWARD:-512}; EPOCHS=${EPOCHS:-4}; CHUNK=20
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd /opt/act

python /opt/upstream/docker/fetch_sample.py "$WORK/data" || { echo "[demo] RESULT: FAIL (download)"; exit 1; }
export AIREXO_DATA="$WORK/data" AIREXO_VAL_SCENES=2 AIREXO_WORKERS=0

stage() {
    local name=$1 lr=$2
    shift 2
    echo "[demo] $name ..."
    python -W ignore train.py --ckpt_dir "$WORK/$name" --policy_class ACT --task_name gather_balls \
        --batch_size 4 --seed 0 --num_epochs "$EPOCHS" --save_epoch 100 --lr "$lr" --freq 10 \
        --kl_weight 10 --chunk_size $CHUNK --hidden_dim "$HIDDEN" --dim_feedforward "$FEEDFORWARD" \
        "$@" > "$WORK/$name.log" 2>&1 || { tail -5 "$WORK/$name.log"; echo "[demo] RESULT: FAIL ($name)"; exit 1; }
}
stage pretrain 2e-5 --in_the_wild
stage finetune 1e-5 --resume_ckpt "$WORK/pretrain/policy_last.ckpt"
python -W ignore docker/check_demo.py "$WORK" "$HIDDEN" "$FEEDFORWARD" "$CHUNK"
