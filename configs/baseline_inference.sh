
#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# Baseline aLIGO pretrained DDIM inference configuration
# ------------------------------------------------------------
#
# Run from the repository root:
#
# TEST_DATA="/path/to/test_dataset.h5" \
#     bash configs/baseline_inference.sh
#
# Defaults to one observation (index 0).
# Override IDX, OUTDIR or PLOT_DOMAIN if required.
# ------------------------------------------------------------

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CKPT="${PROJECT_ROOT}/pretrained_notebook_model/model_diffusion.pth"
META_STATS="${PROJECT_ROOT}/pretrained_notebook_model/meta_stats.npz"

TEST_DATA="${TEST_DATA:-}"
OUTDIR="${OUTDIR:-${PROJECT_ROOT}/figures/baseline_inference}"

IDX="${IDX:-0}"
PLOT_DOMAIN="${PLOT_DOMAIN:-w}"

if [[ ! -f "$CKPT" || ! -f "$META_STATS" ]]; then
    echo "Error: Pretrained checkpoint or metadata not found."
    exit 1
fi

if [[ -z "$TEST_DATA" || ! -f "$TEST_DATA" ]]; then
    echo "Error: Set TEST_DATA to an existing HDF5 dataset."
    exit 1
fi

python "${PROJECT_ROOT}/src/core/inference.py" \
    --ckpt "$CKPT" \
    --meta_stats "$META_STATS" \
    --data "$TEST_DATA" \
    --outdir "$OUTDIR" \
    --steps 200 \
    --t0 800 \
    --schedule cosine \
    --init y2t \
    --n_avg 16 \
    --selfcond_ema 0.95 \
    --eta_lowt 0.0 \
    --uncertainty envelope \
    --sigma_mode std \
    --plot_domain "$PLOT_DOMAIN" \
    --plot_mode cr \
    --plot_every 1 \
    --idx "$IDX" \
    --seed 1234 \
    --amp
