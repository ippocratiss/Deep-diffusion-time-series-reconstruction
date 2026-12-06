
#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# Baseline aLIGO diffusion model training configuration
# ------------------------------------------------------------
#
# Run from the repository root:
#
# TRAIN_DATA="/path/to/training_dataset.h5" \
#     bash configs/baseline_train.sh
#
# The input dataset must already exist.
# Training outputs are saved locally under data/.
# ------------------------------------------------------------

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

TRAIN_DATA="${TRAIN_DATA:-}"
MODEL_DIR="${MODEL_DIR:-${PROJECT_ROOT}/data/training_runs/baseline_huber_eps}"

if [[ -z "$TRAIN_DATA" || ! -f "$TRAIN_DATA" ]]; then
    echo "Error: Set TRAIN_DATA to an existing HDF5 dataset."
    exit 1
fi

python "${PROJECT_ROOT}/src/core/train.py" \
    --data "$TRAIN_DATA" \
    --model_dir "$MODEL_DIR" \
    --sigma_mode std \
    --whiten_scale none \
    --pad_side left \
    --T 1000 \
    --base_ch 64 \
    --depth 3 \
    --time_dim 128 \
    --kernel 3 \
    --epochs 45 \
    --batch_size 32 \
    --num_workers 4 \
    --lr 2e-4 \
    --warmup_steps 1000 \
    --cosine_decay \
    --min_lr_scale 0.1 \
    --amp \
    --ema \
    --ema_decay 0.999 \
    --clip_grad 1.0 \
    --clamp_inputs 10.0 \
    --p_selfcond 0.5 \
    --t_cover strat \
    --t_bins 64 \
    --t_min_frac 0.0 \
    --loss huber \
    --huber_beta 0.5 \
    --x0_loss_weight 0.0 \
    --json-log \
    --log-interval 10
