# RUN COMMANDS

This document provides example commands for the gravitational-waveform reconstruction pipeline, including data generation, model training, DDIM inference, domain adaptability, glitch analysis, detector-noise transfer and benchmarking.

For a guided introduction to the methodology, see [`src/notebooks/pipeline_walkthrough.ipynb`](src/notebooks/pipeline_walkthrough.ipynb).

## Getting Started

Run commands from the **repository root** in a Python environment with the necessary dependencies installed.

The project uses PyCBC and LALSuite for waveform generation and analysis. Linux or Windows Subsystem for Linux (WSL) is recommended, as native Windows installation of PyCBC can encounter compiler and dependency compatibility issues.

The README contains the main installation instructions.

### Recommended Entry Points

Two Bash scripts provide the baseline training and inference configurations.

**Baseline training**

```bash
TRAIN_DATA="/path/to/dataset_train_clean.h5" \
bash configs/baseline_train.sh
```

This uses the baseline conditional UNet architecture and the Huber diffusion-noise prediction objective, with auxiliary reconstruction loss disabled.

By default, the training script writes its outputs to:

`data/training_runs/baseline_huber_eps/`

Override this location by setting `MODEL_DIR`:

```bash
TRAIN_DATA="/path/to/dataset_train_clean.h5" \
MODEL_DIR="/path/to/training_output" \
bash configs/baseline_train.sh
```

**Pretrained D1 inference**

```bash
TEST_DATA="/path/to/dataset_test_no_glitch.h5" \
bash configs/baseline_inference.sh
```

This uses the pretrained D1 checkpoint distributed in:

```text
pretrained_notebook_model/
├── model_diffusion.pth
└── meta_stats.npz
```

The inference preset uses measurement-seeded DDIM sampling with 200 steps, initial timestep 800 and an ensemble of 16 reconstructions.

It reconstructs sample index 0 by default. To select another sample:

```bash
TEST_DATA="/path/to/dataset_test_no_glitch.h5" \
IDX=100 \
bash configs/baseline_inference.sh
```

The default output directory is `figures/baseline_inference/`. Override it using `OUTDIR`, or change the plot domain using `PLOT_DOMAIN`.

The large research HDF5 datasets and experimental outputs are not distributed with the repository. Generate the required datasets using Section 1 or supply compatible existing files.

### Path Conventions

The commands below are templates for individual research workflows.

Replace uppercase placeholders with paths appropriate to your system. For example:

| Placeholder | Meaning |
|---|---|
| `TRAIN_DATA_PATH` | Training HDF5 dataset |
| `TEST_DATA_PATH` | Test HDF5 dataset |
| `MODEL_PATH` | Model checkpoint (`model_diffusion.pth`) |
| `MODEL_DIR` | Directory for training outputs |
| `OUTPUT_DIR` | General output directory |
| `FIGURE_OUTDIR` | Directory for figures and plotting results |
| `CACHE_EVAL_DIR` | Directory for cached inference results |
| `METRICS_CSV_PATH` | Existing reconstruction metrics CSV |
| `ET_MODEL_PATH` | ET-B-trained model checkpoint |
| `ET_TEST_DATA_PATH` | ET-B test HDF5 dataset |
| `HOME_MODEL_PATH` | First checkpoint for domain-adaptability comparison |
| `ADAPTED_MODEL_PATH` | Second checkpoint for domain-adaptability comparison |
| `GLITCH_TEST_NO_PATH` | Glitch-free paired test dataset |
| `GLITCH_TEST_WITH_PATH` | Glitch-contaminated paired test dataset |
| `SWAPPED_DATA_PATH` | Dataset generated using an alternative waveform approximant |
| `BENCHMARK_OUTDIR` | PyCBC/diffusion benchmarking output directory |

Additional dataset or output placeholders are defined locally within the relevant commands.

Index-list placeholders, such as `GRID_IDXS_3X3`, represent comma-separated integers:

```text
0,10,25,40,55,70,85,100,115
```

Replace placeholders before executing the corresponding command. Quote actual paths containing spaces.

For commands using a custom checkpoint, its associated `meta_stats.npz` must also be available in a location recognised by the inference script, or explicitly supplied using `--meta_stats`.

---

## 1. Data Generation

Dataset generation uses:

`src/data_generation/generate_data.py`

The baseline uses SEOBNRv4 binary black-hole waveforms, 4096 Hz sampling, zero component spins, and a fixed observation window from −1.00 s to +0.05 s relative to merger.

### 1.1 Clean aLIGO Data

Generate clean training waveforms and corresponding noisy observations using the aLIGO ZeroDetHighPower noise PSD.

```bash
python src/data_generation/generate_data.py \
  --mode random \
  --output-dir OUTPUT_DIR \
  --clean-only \
  --seed 123 \
  --train-num-samples 20000 \
  --test-num-samples 2500 \
  --train-output-name dataset_train_clean.h5 \
  --test-no-glitch-name dataset_test_no_glitch.h5 \
  --mass1-min 10 \
  --mass1-max 90 \
  --mass2-min 10 \
  --mass2-max 90 \
  --snr-min 5 \
  --snr-max 30 \
  --spin1-min 0 \
  --spin1-max 0 \
  --spin2-min 0 \
  --spin2-max 0 \
  --f-lower 20 \
  --sampling-rate 4096 \
  --detector-mode ligo \
  --waveform-mode snapshot \
  --snapshot-left -1.0 \
  --snapshot-right 0.05 \
  --snapshot-snr-scaling raw \
  --checkpoint-every 100 \
  --resume
```

The sample counts are configurable examples rather than requirements of the pretrained checkpoint.

For a single binary configuration, use `--mode fixed` with `--mass1`, `--mass2` and `--snr`. Structured datasets can be generated using `--mode grid` and the corresponding grid options.

The generator supports periodic progress checkpointing. With `--resume`, a compatible interrupted generation run can continue without starting from the beginning.

### 1.2 Physical ET-B Data — Case B

In Case B, the waveform, detector noise and SNR are defined using the Einstein Telescope ET-B PSD. The full physical observation is generated before extracting the fixed-length snapshot.

The supplied ET-B PSD file is:

`src/ETB_PSD/ETB_PSD.txt`

It contains amplitude spectral density (ASD) values, so `--et-psd-input asd` is required.

```bash
python src/data_generation/generate_data.py \
  --mode random \
  --output-dir ET_DATA_DIR \
  --clean-only \
  --seed 123 \
  --train-num-samples 9000 \
  --test-num-samples 1000 \
  --train-output-name dataset_train_clean.h5 \
  --test-no-glitch-name dataset_test_no_glitch.h5 \
  --mass1-min 10 \
  --mass1-max 90 \
  --mass2-min 10 \
  --mass2-max 90 \
  --snr-min 20 \
  --snr-max 40 \
  --spin1-min 0 \
  --spin1-max 0 \
  --spin2-min 0 \
  --spin2-max 0 \
  --f-lower 20 \
  --sampling-rate 4096 \
  --detector-mode et \
  --et-psd-file src/ETB_PSD/ETB_PSD.txt \
  --et-psd-input asd \
  --et-psd-label ET-B \
  --et-f-lower 5 \
  --aligo-equivalent-f-lower 20 \
  --waveform-mode snapshot \
  --snapshot-left -1.0 \
  --snapshot-right 0.05 \
  --snapshot-snr-scaling raw \
  --save-psd \
  --checkpoint-every 100 \
  --resume
```

The physical ET-B PSD is saved with the generated observations using `--save-psd`. This is important because subsequent preprocessing and reconstruction must use the corresponding detector PSD.

### 1.3 Controlled ET-B Noise Transfer — Case A

Case A is a controlled detector-noise replacement experiment rather than a fully physical ET-B observation.

The clean waveform generation remains based on the aLIGO configuration. ET-B-coloured noise is generated separately and scaled according to the selected source-RMS convention.

```bash
python src/data_generation/generate_data.py \
  --mode random \
  --output-dir OUTPUT_DIR \
  --clean-only \
  --test-only \
  --seed 123 \
  --test-num-samples 100 \
  --mass1-min 10 \
  --mass1-max 90 \
  --mass2-min 10 \
  --mass2-max 90 \
  --snr-min 5 \
  --snr-max 30 \
  --f-lower 20 \
  --sampling-rate 4096 \
  --detector-mode et_noise_swap \
  --noise-scale-mode source-rms \
  --et-psd-file src/ETB_PSD/ETB_PSD.txt \
  --et-psd-input asd \
  --et-f-lower 5 \
  --aligo-equivalent-f-lower 20 \
  --waveform-mode snapshot \
  --snapshot-left -1.0 \
  --snapshot-right 0.05 \
  --save-psd \
  --checkpoint-every 100 \
  --resume
```

Case A and Case B answer different scientific questions and should not be treated as interchangeable datasets.

### 1.4 Glitch-Contaminated Data

The generator can create training samples containing synthetic glitches, together with paired glitch-free and glitch-contaminated test observations.

The following example uses a hybrid population of sine-Gaussian and chirplet glitches.

```bash
python src/data_generation/generate_data.py \
  --mode grid \
  --output-dir GLITCH_DATA_DIR \
  --seed 123 \
  --train-num-samples 20000 \
  --test-num-samples 2500 \
  --train-output-name dataset_train_glitch.h5 \
  --test-no-glitch-name dataset_test_no_glitch.h5 \
  --test-with-glitch-name dataset_test_with_glitch.h5 \
  --mass1-min 10 \
  --mass1-max 90 \
  --mass2-min 10 \
  --mass2-max 90 \
  --snr-min 5 \
  --snr-max 30 \
  --spin1-min 0 \
  --spin1-max 0 \
  --spin2-min 0 \
  --spin2-max 0 \
  --grid-steps 5 \
  --shuffle \
  --overgen-factor 1.05 \
  --f-lower 20 \
  --sampling-rate 4096 \
  --glitch-type hybrid \
  --glitch-hybrid-p-chirplet 0.5 \
  --glitch-overlap-mode auto \
  --glitch-overlap-prob 0.5 \
  --glitch-inside-window 0.4 \
  --glitch-t-margin-outside 1.5 \
  --glitch-no-overlap \
  --glitch-min-sep-sigma 6.0 \
  --glitch-window-sigma 6.0 \
  --glitch-snr-mode uniform \
  --glitch-snr-min 10 \
  --glitch-snr-max 30 \
  --glitch-f0-mode uniform \
  --glitch-f0-min 80 \
  --glitch-f0-max 300 \
  --glitch-Q-mode uniform \
  --glitch-Q-min 4 \
  --glitch-Q-max 40 \
  --glitch-chirp-rate-mode uniform \
  --glitch-chirp-rate-min -300 \
  --glitch-chirp-rate-max 300 \
  --glitch-jitter-f0-frac 0.05 \
  --glitch-jitter-Q-frac 0.10 \
  --train-p0 0.0 \
  --train-p1 0.85 \
  --train-p2 0.15 \
  --test-with-p1 0.85 \
  --test-with-p2 0.15 \
  --checkpoint-every 100 \
  --resume
```

Glitch population probabilities, overlap conditions, frequency ranges and glitch SNRs can be adjusted independently.

---

## 2. Model Training

Training uses:

`src/core/train.py`

### 2.1 Baseline aLIGO Training

The recommended baseline configuration is provided in:

`configs/baseline_train.sh`

```bash
TRAIN_DATA="/path/to/dataset_train_clean.h5" \
bash configs/baseline_train.sh
```

This configuration uses:

| Parameter | Value |
|---|---|
| UNet base channels | 64 |
| Network depth | 3 |
| Timestep embedding dimension | 128 |
| Diffusion timesteps | 1000 |
| Training epochs | 45 |
| Batch size | 32 |
| Initial learning rate | 2e-4 |
| Learning-rate schedule | 1000-step warmup, cosine decay |
| Loss | Huber epsilon prediction |
| Huber beta | 0.5 |
| Auxiliary reconstruction-loss weight | 0.0 |
| Self-conditioning probability | 0.5 |
| Timestep sampling | 64 stratified bins |
| EMA decay | 0.999 |
| Input clamp | ±10 |

The loss objective is the Huber loss between the injected Gaussian diffusion noise and the noise predicted by the conditional UNet. Auxiliary waveform-reconstruction, spectral and match losses are not part of this baseline objective.

To alter training parameters, edit the configuration preset or invoke `train.py` directly with the corresponding command-line arguments.

To resume a compatible interrupted training run, add `--resume` to the underlying Python command.

### 2.2 ET-B Training

The ET-B model uses the same principal architecture and epsilon-prediction objective, but is trained on a physical ET-B dataset and uses 70 epochs in this example.

```bash
python src/core/train.py \
  --data ET_TRAIN_DATA_PATH \
  --model_dir ET_MODEL_DIR \
  --sigma_mode std \
  --whiten_scale none \
  --T 1000 \
  --base_ch 64 \
  --depth 3 \
  --time_dim 128 \
  --kernel 3 \
  --epochs 70 \
  --batch-size 32 \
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
```

The ET-B training dataset must contain the PSD information needed to perform detector-specific whitening consistently.

The same training entry point can also be used for the low-mass, high-mass and glitch-trained models by supplying their respective datasets and output directories.

---

## 3. DDIM Inference

General inference uses:

`src/core/inference.py`

The pretrained D1 model is located in `pretrained_notebook_model/`. Other research checkpoints can be supplied through `--ckpt`.

### 3.1 Pretrained Baseline Inference

Use the repository's inference preset for the simplest workflow:

```bash
TEST_DATA="/path/to/dataset_test_no_glitch.h5" \
bash configs/baseline_inference.sh
```

The preset uses 200 DDIM sampling steps, `t0=800`, a cosine sampling schedule, `y2t` initialisation, and ensemble averaging with `n_avg=16`.

For a different sample or output directory:

```bash
TEST_DATA="/path/to/dataset_test_no_glitch.h5" \
IDX=100 \
OUTDIR="/path/to/inference_results" \
PLOT_DOMAIN=td \
bash configs/baseline_inference.sh
```

`PLOT_DOMAIN=w` selects whitened strain, while `PLOT_DOMAIN=td` selects the inverse-whitened time-domain representation.

### 3.2 Cached Inference Across a Dataset

For large-scale reconstruction, metrics and cached outputs:

```bash
python src/core/inference.py \
  --ckpt MODEL_PATH \
  --data TEST_DATA_PATH \
  --outdir CACHE_EVAL_DIR \
  --steps 200 \
  --t0 800 \
  --schedule cosine \
  --init y2t \
  --n_avg 16 \
  --uncertainty envelope \
  --plot_domain td \
  --plot_mode cr \
  --plot_clean_td raw \
  --idx_every 100 \
  --idx_max 30000 \
  --plot_every 100 \
  --match_psd dataset \
  --seed 1234 \
  --resume \
  --amp
```

The indices, number of reconstructions and output frequency can be adjusted to reduce computational requirements.

Useful optional diagnostics include:

- `--metrics_extra` for additional reconstruction metrics.
- `--plot_psd` and `--plot_spectrum` for frequency-domain diagnostics.
- `--domain_check` for whitening/inverse-whitening consistency information.
- `--save_npy_every N` to retain selected reconstruction arrays.

### 3.3 Publication Reconstruction Grids

The inference script supports both 1×3 and 3×3 publication-style reconstruction figures.

The following example generates a 3×3 grid:

```bash
python src/core/inference.py \
  --ckpt MODEL_PATH \
  --data TEST_DATA_PATH \
  --outdir FIGURE_OUTDIR \
  --idx_list GRID_IDXS_3X3 \
  --figure_mode grid3x3 \
  --steps 200 \
  --t0 800 \
  --schedule cosine \
  --init y2t \
  --n_avg 16 \
  --uncertainty envelope \
  --plot_domain td \
  --plot_mode all \
  --plot_clean_td raw \
  --standardised_plot \
  --no_grid_share_x \
  --amp
```

For a 1×3 figure, change `--figure_mode` to `grid1x3` and provide three indices using `--idx_list`.

The `--standardised_plot` option applies the publication-oriented formatting preset. Explicitly supplied plotting options can override the relevant defaults.

The `--no_grid_share_x` option retains numerical x-axis labels across the grid.

---

## 4. Baseline Metrics and Plotting

The script `src/metrics_and_plotting/baseline_metrics_plotting.py` provides three subcommands.

### 4.1 Generate Representative Index Lists

```bash
python src/metrics_and_plotting/baseline_metrics_plotting.py make_idx_list_per_combo \
  --h5 TEST_DATA_PATH \
  --outdir FIGURE_OUTDIR \
  --per-combo 3 \
  --unordered \
  --seed 1234
```

This generates indices for representative combinations of binary masses.

### 4.2 SNR Versus Reconstruction Match

```bash
python src/metrics_and_plotting/baseline_metrics_plotting.py snr_vs_matchscore \
  --ckpt MODEL_PATH \
  --data TEST_DATA_PATH \
  --outdir FIGURE_OUTDIR \
  --inference-script src/core/inference.py \
  --n-points 500 \
  --snr-min 5 \
  --snr-max 30 \
  --bin-width 2.5 \
  --steps 200 \
  --t0 800 \
  --schedule cosine \
  --init y2t \
  --n-avg 16 \
  --uncertainty envelope \
  --plot-domain td \
  --plot-mode cr \
  --plot-clean-td raw \
  --match-psd dataset \
  --color-by mtotal
```

The script can invoke `inference.py` to generate reconstruction metrics. If the required inference results already exist, use `--skip-inference`.

### 4.3 Match-Score Mass Grid

```bash
python src/metrics_and_plotting/baseline_metrics_plotting.py match_score_grid \
  --csv METRICS_CSV_PATH \
  --h5 TEST_DATA_PATH \
  --outdir FIGURE_OUTDIR \
  --auto-range
```

This generates the mass-dependent match-score visualisation from previously calculated metrics.

---

## 5. Domain Adaptability

Domain adaptability experiments compare reconstruction performance between models trained on different binary-mass populations.

The script is:

`src/metrics_and_plotting/domain_adaptability.py`

### 5.1 Compare Models on a Shared Dataset

```bash
python src/metrics_and_plotting/domain_adaptability.py \
  --data TEST_DATA_PATH \
  --home_ckpt HOME_MODEL_PATH \
  --adapted_ckpt ADAPTED_MODEL_PATH \
  --home_model_domain low \
  --adapted_model_domain high \
  --outdir OUTPUT_DIR \
  --all \
  --steps 200 \
  --t0 800 \
  --schedule cosine \
  --init y2t \
  --n_avg 16 \
  --plot_clean_td raw \
  --match_psd aligo \
  --uncertainty envelope \
  --resume \
  --amp
```

Replace `--all` with `--idx INDEX` or `--idx_list INDEX1,INDEX2,...` to evaluate a subset.

### 5.2 Publication 2×3 Comparison Grid

The first three indices use `GRID_TOP_DATA_PATH`, and the final three use `GRID_BOTTOM_DATA_PATH`.

```bash
python src/metrics_and_plotting/domain_adaptability.py \
  --home_ckpt HOME_MODEL_PATH \
  --adapted_ckpt ADAPTED_MODEL_PATH \
  --home_model_domain low \
  --adapted_model_domain high \
  --outdir FIGURE_OUTDIR \
  --figure_mode grid2x3 \
  --grid_top_data GRID_TOP_DATA_PATH \
  --grid_bottom_data GRID_BOTTOM_DATA_PATH \
  --idx_list DOMAIN_GRID_IDXS_2X3 \
  --steps 200 \
  --t0 800 \
  --schedule cosine \
  --init y2t \
  --n_avg 16 \
  --plot_clean_td raw \
  --match_psd aligo \
  --uncertainty envelope \
  --standardised_plot \
  --no_grid_share_x \
  --amp
```

### 5.3 Replot Trends from Existing Metrics

```bash
python src/metrics_and_plotting/domain_adaptability.py \
  --plot_from_csv METRICS_CSV_PATH \
  --outdir FIGURE_OUTDIR \
  --trend_method both \
  --trend_x total_mass \
  --trend_metric match \
  --trend_series domain \
  --trend_band
```

Add `--empirical_domain_analysis` to generate the empirical mass-domain analysis figures.

---

## 6. Glitch Analysis

Glitch analysis uses:

`src/metrics_and_plotting/glitch_analysis.py`

### 6.1 Paired Glitch/No-Glitch Reconstruction Metrics

```bash
python src/metrics_and_plotting/glitch_analysis.py run_metrics \
  --ckpt MODEL_PATH \
  --data_no GLITCH_TEST_NO_PATH \
  --data_gl GLITCH_TEST_WITH_PATH \
  --outdir OUTPUT_DIR \
  --steps 200 \
  --t0 800 \
  --schedule cosine \
  --init y2t \
  --n_avg 16 \
  --plot_clean_td raw \
  --match_psd aligo \
  --resume \
  --amp
```

This compares reconstruction performance on paired observations with and without glitches.

### 6.2 Quantitative Glitch Figures

```bash
python src/metrics_and_plotting/glitch_analysis.py plot \
  --csv METRICS_CSV_PATH \
  --outdir FIGURE_OUTDIR \
  --plots all \
  --paper-style \
  --dpi 300
```

### 6.3 Publication 2×3 Glitch Reconstruction Grid

```bash
python src/metrics_and_plotting/glitch_analysis.py plot_grid2x3 \
  --ckpt MODEL_PATH \
  --data_gl GLITCH_TEST_WITH_PATH \
  --outdir FIGURE_OUTDIR \
  --idx_list GLITCH_GRID_IDXS_2X3 \
  --steps 200 \
  --t0 800 \
  --schedule cosine \
  --init y2t \
  --n_avg 16 \
  --plot_clean_td raw \
  --match_psd aligo \
  --standardised_plot \
  --no_grid_share_x \
  --amp
```

Provide exactly six indices for the 2×3 grid.

---

## 7. ET-B Reconstruction Analysis

ET-B inference and plotting use:

`src/metrics_and_plotting/ETB_noise_plots.py`

The script evaluates ET-B observations, calculates reconstruction metrics and generates publication-style waveform grids.

### 7.1 ET-B 3×3 Reconstruction Grid

```bash
python src/metrics_and_plotting/ETB_noise_plots.py \
  --ckpt ET_MODEL_PATH \
  --data ET_TEST_DATA_PATH \
  --outdir FIGURE_OUTDIR \
  --grid-layout 3x3 \
  --grid-idxs ET_GRID_IDXS_3X3 \
  --steps 200 \
  --t0 800 \
  --schedule cosine \
  --init y2t \
  --n-avg 6 \
  --uncertainty envelope \
  --match-psd dataset \
  --plot-space whitened \
  --snr-display et \
  --no-share-x \
  --skip-scatter \
  --amp
```

The supplied index list must contain nine observations in the intended panel order.

This example generates the selected reconstruction grid without running the full SNR-match scatter evaluation. Remove `--skip-scatter` when the additional scatter evaluation is required.

The main options include:

- `--plot-space whitened` for reconstruction in the whitened domain.
- `--plot-space raw` for physical strain.
- `--snr-display both` to show ET and aLIGO-equivalent SNR values.
- `--snr-equivalent-scope full` or `snapshot` to select the SNR conversion scope.
- `--no-share-x` to retain x-axis labels throughout the grid.

The appropriate detector PSD must be stored in the ET-B dataset.

---

## 8. Alternative Waveform Approximants

The script `src/metrics_and_plotting/swapping_approximant.py` evaluates reconstruction performance on test data generated using a waveform approximant different from the one used during training.

```bash
python src/metrics_and_plotting/swapping_approximant.py \
  --ckpt MODEL_PATH \
  --data SWAPPED_DATA_PATH \
  --outdir SWAPPED_OUTPUT_DIR \
  --grid-idxs APPROX_GRID_IDXS_2X2 \
  --steps 200 \
  --t0 800 \
  --schedule cosine \
  --init y2t \
  --n-avg 16 \
  --uncertainty envelope \
  --match-psd dataset \
  --plot-mode all \
  --skip-scatter \
  --amp
```

Provide four indices for the 2×2 grid.

Remove `--skip-scatter` to include the additional SNR-match evaluation. Use `--eval-idxs` to restrict the scatter evaluation to a subset.

---

## 9. Dataset Inspection

The model-free inspection script is:

`src/metrics_and_plotting/inspect_data.py`

It is useful for checking raw signal and noise amplitudes, noisy measurements, PSD information and other dataset properties before training or inference.

```bash
python src/metrics_and_plotting/inspect_data.py \
  --data TEST_DATA_PATH \
  --outdir OUTPUT_DIR \
  --idxs 0,1,2 \
  --sampling-rate 4096 \
  --xlim-min -1.0 \
  --xlim-max 0.05 \
  --dpi 180
```

---

## 10. PyCBC Inference Benchmarking

The benchmarking workflow compares conditional diffusion reconstruction against conventional Bayesian parameter estimation using PyCBC Inference.

Entry point:

`src/benchmarking/benchmarking.py`

**Note:** Bayesian parameter estimation can be computationally expensive. These commands are intended for research benchmarking rather than the introductory notebook walkthrough.

### 10.1 Balanced Benchmark with Diffusion Enabled

```bash
python src/benchmarking/benchmarking.py \
  --data TEST_DATA_PATH \
  --ckpt MODEL_PATH \
  --outdir BENCHMARK_OUTDIR \
  --model_dir src/core \
  --modes visual_plot,accuracy,efficiency,snr_match_plot \
  --selection balanced \
  --target_n 30 \
  --snr_min 10 \
  --snr_max 30 \
  --snr_bins 4 \
  --mass_bins 3 \
  --q_bins 3 \
  --q_min 0.35 \
  --include_diffusion \
  --steps 200 \
  --t0 800 \
  --schedule cosine \
  --init y2t \
  --n_avg 16 \
  --plot_clean_td raw \
  --psd_mode aligo \
  --pe_mass_prior_mode around_true \
  --pe_mass_prior_width 10 \
  --pe_sampler ultranest \
  --pe_nlive 220 \
  --pe_dlogz 0.8 \
  --resume \
  --amp
```

This is a configurable benchmark template, not a claim that the selected sample count reproduces the exact published benchmark.

The sampler settings, prior ranges and number of observations can be changed to explore different accuracy/runtime trade-offs.

### 10.2 Benchmark Selected Indices

To use an explicit list of samples, replace the balanced-selection arguments with:

```bash
--idx_list BENCHMARK_IDXS
```

The `--idx_list` value should contain comma-separated sample indices.

For a matched-filter-only benchmark, omit `--include_diffusion`. The diffusion model checkpoint is then not required for diffusion inference.

---

## 11. Command-Line Help

All main entry-point scripts expose their supported options using `--help`.

```bash
# Data generation
python src/data_generation/generate_data.py --help

# Training
python src/core/train.py --help

# Inference
python src/core/inference.py --help

# Baseline metrics
python src/metrics_and_plotting/baseline_metrics_plotting.py --help

# Domain adaptability
python src/metrics_and_plotting/domain_adaptability.py --help

# Glitch analysis
python src/metrics_and_plotting/glitch_analysis.py --help

# ET-B reconstruction
python src/metrics_and_plotting/ETB_noise_plots.py --help

# Approximant swapping
python src/metrics_and_plotting/swapping_approximant.py --help

# Dataset inspection
python src/metrics_and_plotting/inspect_data.py --help

# PyCBC benchmarking
python src/benchmarking/benchmarking.py --help
```

The scripts may evolve as the project develops. If a particular argument is not recognised, consult the corresponding script's current `--help` output.

## Reproducibility Notes

- **Pretrained model:** The D1 checkpoint and its associated metadata are included under `pretrained_notebook_model/`.
- **Training data:** Large HDF5 datasets are not included in the repository and must be generated or supplied separately.
- **Detector PSDs:** Inference preprocessing must use the PSD convention appropriate to the model and dataset. Detector-specific PSDs should not be silently replaced with aLIGO defaults.
- **Training objective:** The baseline training configuration uses Huber diffusion-noise prediction with auxiliary reconstruction loss disabled.
- **Ensemble inference:** The baseline uses 16 DDIM reconstructions. Other workflows may use different ensemble sizes.
- **Random seeds:** Seeds support reproducible sampling, although exact numerical reproducibility can depend on hardware, library versions and GPU operations.
- **Outputs:** Generated datasets, checkpoints, figures and evaluation results should be saved outside the tracked source-code directories unless explicitly intended for distribution.
- **Experimental settings:** The commands above are practical templates. For exact historical experiment reproduction, consult the settings saved alongside the corresponding training runs and the accompanying paper.

For a complete interactive explanation of the method, use `src/notebooks/pipeline_walkthrough.ipynb`. For installation, repository structure and a general overview, refer to the main README.
