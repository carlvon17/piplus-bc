#!/usr/bin/env bash
# Reproduce the supervised policy used in the BotLab project.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD/third_party/supervisualmimic/src:$PWD/third_party/mjlab/src"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE=offline WANDB_DISABLED=true
if [[ $(uname -s) == Linux ]]; then export MUJOCO_GL="${MUJOCO_GL:-egl}"; fi
root="${PI_RUN_ROOT:-outputs/training}"
table="${PI_FEEDBACK_TABLE:-outputs/cache/train_feedback.npz}"
seed=${1:-261228}
case "$seed" in
    check)
        if [[ ! -f "$table" ]]; then
            echo "Optional feedback cache absent. Training will generate it on demand."
            exit 0
        fi ;;
    feedback|261228) ;;
    *) echo 'Expected check, feedback or 261228' >&2; exit 2 ;;
esac
if [[ -f "$table" ]]; then
    python3 -m piplus_bc.feedback "$table" --verify
else
    python3 -m piplus_bc.feedback "$table"
fi
if [[ "$seed" != 261228 ]]; then exit 0; fi
r="$root/$seed"
# Tutor resets everyone to frame 0 on refresh. Include the longest finish.
length=$(python3 -c 'import json
with open("data/motions/manifest.json") as f:
    clips = json.load(f)["clips"]
print(max(840, max(c["audit"]["frames"] for c in clips if c["split"]=="train")))')
common=(--seed "$seed" --table "$table" --length "$length" --n 768 --batch 1024 --max-lag 0 --dt .005 --weight 1)
pretrain() { python3 -u -m piplus_bc.pretrain "${common[@]}" "$@"; }
pretrain --run "$r/init" --steps 5000 --refresh 2000 --eval 1000 \
    --mix .35 .40 .10 .15 --noise .025 --lr .00025 --ema .03
pretrain --run "$r/refine" --init "$r/init/actor.pt" --steps 3000 --refresh 1500 --eval 500 \
        --mix .25 .35 .2 .2 --noise .022 --lr .00008 --ema .02 --blend .5 --max-blend .65
echo "Completed supervised training for $seed"
