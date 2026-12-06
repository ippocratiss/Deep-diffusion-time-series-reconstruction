# Picking up good vibrations
### Deep conditional diffusion for denoising gravitational-wave signals

A conditional denoising-diffusion framework that reconstructs binary black-hole (BBH) gravitational-wave signals **directly in the strain domain**. Companion code to the paper by **Charles A. Smith** and **Ippocratis D. Saltas**.

## Results at a glance

- **~178× faster than `PyCBC Inference`** at the cost of ~4% in median match (0.949 vs 0.988) on a controlled 12-sample benchmark spanning SNR ∈ [10, 30].
- **Robust to detector glitches** — trained on a hybrid Sine-Gaussian + Chirplet mixture; the match-score penalty scales smoothly with glitch SNR and stays localised to the glitch window rather than leaking into the rest of the waveform.
- **Promising detector transfer after whitening** — the aLIGO-trained model reconstructs Einstein Telescope (ET-B) signals with match ≳ 0.9 without retraining (single-detector channel and static-colour noise). 
- **Per-sample uncertainty for free** — the pointwise envelope of a 16-member ensemble brackets the true waveform in ~75% of time samples.

→ **Try it end-to-end:** [`src/notebooks/pipeline_walkthrough.ipynb`](src/notebooks/pipeline_walkthrough.ipynb) — pretrained checkpoint included.

## What this enables

Measurement-seeded diffusion denoising is best thought of as a fast, light-weight pre-processing stage that sits upstream of existing gravitational-wave pipelines. In particular, as a glitch-mitigation step where matched filtering is contaminated by non-Gaussian transients, as a template-free reference for residual searches for departures from general relativity, as a sanity check on matched-filter templates, and as a cleaned input for downstream Bayesian samplers. It is complementary — rather than competitive — to direct neural posterior-estimation tools.

<p align="center">
  <img src="/assets/Figure_Pipeline.png"
       width="1000"
       alt="Conditional diffusion pipeline for gravitational-waveform reconstruction">
</p>

The pipeline has four stages: **data generation** (PyCBC), **preprocessing** (PSD whitening + per-sample normalisation), **training a conditional 1D UNet** to predict the diffusion noise, and **inference** via measurement-seeded DDIM sampling ensembled over 16 independent reverse passes to produce both a mean reconstruction and an uncertainty envelope. The uncertainty envelope is an estimate of the uncertainty due to the random initialisation of the model at the noisy boundary. 

## Reconstruction examples

Examples from the baseline model across different binary masses and mass ratios at two injected SNRs.

### SNR 12.5 ± 0.5

<p align="center">
  <img src="/assets/Reconstruction_SNR_12p5.png"
       width="1000"
       alt="Baseline gravitational-waveform reconstructions at SNR 12.5">
</p>

### SNR 25.0 ± 0.5

<p align="center">
  <img src="/assets/Reconstruction_SNR_25.png"
       width="1000"
       alt="Baseline gravitational-waveform reconstructions at SNR 25">
</p>

**How to read these plots:** green is the noisy detector measurement, purple is the clean reference waveform, and orange is the diffusion reconstruction. The orange shading is the per-sample spread across independently seeded reverse passes (an *initialisation-uncertainty* band — not a calibrated Bayesian credible interval).

## Method 

A conditional 1D UNet trained within the standard DDPM framework. During training, Gaussian noise is progressively added to clean, whitened waveforms and the network learns to predict it under a Huber loss. Conditioning enters through **(i)** FiLM modulation of the diffusion timestep, **(ii)** the detector measurement itself concatenated as an input channel, **(iii)** the measurement's median frequency as a scalar metadata channel, and **(iv)** self-conditioning on the model's own previous estimate. At inference, the reverse chain is **measurement-seeded** rather than starting from pure Gaussian noise — the observed strain is forward-diffused to an intermediate timestep $t_0 = 800$, then run back to $t = 0$ with a deterministic DDIM sampler for 200 steps. A full description of the training objective, architecture, and ablations is given in the paper.

## Repository layout

```text
code/
├── README.md
├── RUN_COMMANDS.md                     # full experimental command reference
├── LICENSE
├── requirements.txt
├── pyproject.toml
├── assets/                             # figures used in this README
├── configs/
│   ├── baseline_train.sh
│   └── baseline_inference.sh
├── pretrained_notebook_model/
│   ├── model_diffusion.pth             # pretrained baseline D1 checkpoint
│   └── meta_stats.npz
└── src/
    ├── core/                           # UNet model, dataloaders, training, inference
    ├── data_generation/                # synthetic BBH + glitch dataset generation
    ├── benchmarking/                   # PyCBC Inference comparison
    ├── metrics_and_plotting/           # analysis and figure scripts
    ├── ETB_PSD/                        # Einstein Telescope ET-B PSD
    └── notebooks/
        ├── pipeline_walkthrough.ipynb  # end-to-end walkthrough (start here)
        └── glitches.ipynb
```

## Getting started

### Installation

A Python environment with PyTorch, PyCBC, LALSuite and the packages listed in `requirements.txt` is required; install PyTorch with a build appropriate to your hardware.

```bash
conda activate <your-env>
python -m pip install -r requirements.txt
```

### Pretrained model

The repository ships with a baseline D1 checkpoint:

```text
pretrained_notebook_model/
├── model_diffusion.pth
└── meta_stats.npz
```

Run inference on a compatible HDF5 test dataset with:

```bash
TEST_DATA="/path/to/dataset_test_no_glitch.h5" \
bash configs/baseline_inference.sh
```

The sample index, output directory and plot domain are configurable through environment variables.

### Interactive notebook

For an end-to-end walkthrough — synthetic data generation, forward diffusion, the UNet architecture, a small training example, pretrained D1 reconstruction, and visualisation in both whitened and physical strain domains — launch:

```bash
python -m jupyter lab
```

and open [`src/notebooks/pipeline_walkthrough.ipynb`](src/notebooks/pipeline_walkthrough.ipynb). The notebook uses a reduced synthetic dataset and is not intended to reproduce every experiment in the paper.

### Training and additional experiments

To train a baseline model:

```bash
TRAIN_DATA="/path/to/dataset_train_clean.h5" \
bash configs/baseline_train.sh
```

For dataset generation, plotting, glitch experiments, detector-noise transfer, domain-adaptability and PyCBC benchmarking, see:

**[RUN_COMMANDS.md — complete experimental command reference](RUN_COMMANDS.md)**

Large research datasets and experiment outputs are not distributed with the repository. Dataset generation utilities live under `src/data_generation/`.

## Roadmap

Natural extensions beyond this release, as flagged in the paper's conclusions:

- Multi-detector coherent inputs (H1 + L1, or the full LIGO-Virgo-KAGRA network).
- Higher-order waveform modes beyond the dominant quadrupole.
- Longer signals — binary neutron stars and extreme-mass-ratio inspirals.
- Richer metadata conditioning beyond the median frequency.
- Spin-aware training and extrinsic-parameter variation.

Contributions and issues are welcome.

## Paper and citation

**Picking up good vibrations: Deep conditional diffusion for denoising of gravitational-wave signals**
Charles A. Smith and Ippocratis D. Saltas, 2026

> arXiv identifier and formal BibTeX entry will be added as soon as the preprint is posted.

## Licence

Distributed under the terms of the [repository licence](LICENSE).
