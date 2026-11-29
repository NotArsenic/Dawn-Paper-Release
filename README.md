<div align="center">

# DAWN: Regression and Flow Matching on LoRA-Tuned DINOv3 for Thermal-to-Visible Drone Imagery

Chaitanya Dumbre, Rachit Udaseen, Trupti Baraskar

School of Computer Science and Engineering, MIT World Peace University, Pune, India

[Weights](https://huggingface.co/Arsenicc/Dawn-Paper-Release) · [Code](https://github.com/NotArsenic/Dawn-Paper-Release)

</div>

![DAWN on four test frames](assets/teaser.jpg)

*From left to right: thermal input, DAWN, one of eight samples of DAWN-Flow, the photograph and the
spread of the eight DAWN-Flow samples in chroma (σ<sub>ab</sub>, brighter is larger). The bottom row is
fallback-aligned. Where the colour is ambiguous, as on the roofs, the spread is large and the two models
can choose different colours. Images from DroneVehicle.*

## Abstract

We present DAWN, a model that translates a thermal frame taken by a drone in daylight into the
corresponding colour photograph. DAWN represents lightness as an affine bilateral grid over thermal
intensity and predicts only the grid coefficients and a low-resolution chroma map, in one pass of a
7.8M-parameter transformer on LoRA-adapted DINOv3 features. Fitting the grid directly to the test
photographs reaches 24.45 dB L\* PSNR, an approximate ceiling for this representation. On 781 held-out
DroneVehicle test pairs, DAWN reaches 20.48 dB and a CIEDE2000 of 7.84 (mean of three seeds) in
11.02 ms per frame on an RTX 5090. pix2pix trained on the same pairs produces sharper and more colourful
images but is less accurate (18.56 dB, 10.92). Trained as a rectified flow, the same network (DAWN-Flow)
gives per-pixel uncertainty from the spread of its samples, which ranks frames by their error
(Spearman ρ = 0.77) but underestimates it about fivefold, and its accuracy drops to 20.01 dB. A small
CNN in place of the adapted DINOv3 costs 0.61 dB and a frozen DINOv3 0.24 dB, while DINOv3's gated
attention prior, the training schedule and the chroma upsampling bring no measurable gain.

## Method

![Overview of DAWN](assets/architecture.png)

A frozen DINOv3 ViT-S+/16 with rank-8 LoRA on the qkv and output projections of its 12 blocks encodes
the thermal frame. Its patch tokens are added to the input tokens of a transformer of six DiT blocks,
and its last-layer attention enters every block as a logit bias behind a gate initialised at zero.
adaLN-Zero injects the time t and gates every residual branch. DAWN runs the transformer once with
z = 0 and t = 0 and reads its output as the tokens. DAWN-Flow starts from noise, takes two Euler steps
and draws K samples, whose spread gives the uncertainty maps. The tokens unpack into the brightness
grid and the a\*b\* map, which are rendered in CIELAB.

## Results

781 box-aligned DroneVehicle test frames, PSNR and SSIM on L\*. DAWN and DAWN-Flow give the mean and
standard deviation over training seeds 42 to 44, with DAWN-Flow at two Euler steps and K = 8. Time per
frame on an RTX 5090 (batch size 1, bf16).

| method | L\* PSNR (dB) ↑ | CIEDE2000 ↓ | SSIM ↑ | LPIPS ↓ | colour ↑ | vehicles ↓ | ms ↓ |
|---|---|---|---|---|---|---|---|
| affine map | 17.88 | 11.56 | 0.534 | 0.566 | 0.06 | 15.84 | |
| tone curve | 18.14 | 11.22 | 0.532 | 0.546 | 0.20 | 15.89 | |
| pix2pix | 18.56 | 10.92 | 0.427 | **0.405** | **0.89** | 15.20 | **1.24** |
| DAWN-Flow | 20.01 ± 0.05 | 8.37 ± 0.06 | 0.556 ± 0.000 | 0.535 ± 0.001 | 0.64 ± 0.01 | 12.60 ± 0.05 | 15.65 |
| DAWN | **20.48 ± 0.05** | **7.84 ± 0.03** | **0.559 ± 0.000** | 0.547 ± 0.003 | 0.68 ± 0.01 | **12.09 ± 0.04** | 11.02 |
| oracle fit | 24.45 | 3.62 | | | 0.93\* | | |

Colour is colourfulness relative to the photograph, and vehicles is CIEDE2000 in the vehicle region.
The affine map and the tone curve map each pixel's thermal value to a colour fitted on the training
pairs. The oracle fit is the grid and chroma map fitted to the same test frames, an approximate ceiling
for the representation (\*: on the 64 box-aligned validation pairs).

## Installation

Install PyTorch for your CUDA version first, then the package. An RTX 50-series card needs a CUDA 12.8
build.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

The DINOv3 ViT-S+/16 weights are downloaded by timm on first use.

## Data

DroneVehicle is not redistributed here. The scripts download its archives from the Hugging Face Hub,
keep the daytime pairs, align them, remove near-duplicates across splits and write the 5,385 aligned
pairs (3,662 train, 345 validation, 1,378 test) with their manifests to `data/`.

```bash
python scripts/fetch_dronevehicle.py
python scripts/prepare_dronevehicle.py all
```

## Weights

```bash
huggingface-cli download Arsenicc/Dawn-Paper-Release dawn.pt dawn_flow.pt --local-dir checkpoints
```

`dawn.pt` is DAWN (seed 42) and `dawn_flow.pt` is DAWN-Flow, the checkpoints evaluated in the paper.
The other seeds, the ablations and the pix2pix baseline are in `seeds/`, `ablations/` and `baselines/`
(2.4 GB in all, listed with their scores on the model page). None includes the DINOv3 backbone.

## Evaluation and inference

```bash
python scripts/evaluate.py --checkpoint checkpoints/dawn.pt --split test_pairs --device cuda
python scripts/infer.py --checkpoint checkpoints/dawn_flow.pt --input path/to/thermal --device cuda
```

`infer.py` writes the RGB output and, for DAWN-Flow, the L\* and a\*b\* spread maps. DAWN gives a single
deterministic output, so run it with `--samples 1`. `scripts/benchmark_latency.py` measures the cost of
each component.

## Training

```bash
# DAWN
python scripts/train_flow.py --config configs/flow.yaml \
    --override configs/gpu_5090.yaml configs/abl_regression.yaml \
    --device cuda --seed 42 --out-dir runs/dawn

# DAWN-Flow
python scripts/train_flow.py --config configs/flow.yaml --override configs/gpu_5090.yaml \
    --device cuda --seed 42 --out-dir runs/dawn_flow
```

A run takes about 17 GB of GPU memory. Each ablation of DAWN in the paper adds one overlay from
`configs/` (`abl_*.yaml`, `correction.yaml`) after `abl_regression.yaml`. `scripts/check_oracle.py`
measures the ceiling of the representation.

## File structure

```
Dawn-Paper-Release/
├── dawn/                          the Python package
│   ├── data/                      DroneVehicle pipeline
│   │   ├── fetch.py               download, unpack and arrange the archives
│   │   ├── dronevehicle.py        dataset layout, readers, border checks, annotations
│   │   ├── day_filter.py          luminance statistics and the day filter
│   │   ├── align.py               thermal-to-RGB registration from boxes, edge checks, fallback
│   │   ├── dedup.py               near-duplicates across splits (perceptual hashes)
│   │   ├── pairs.py               aligned pairs, manifests and the training dataset
│   │   ├── color.py               sRGB, linear RGB and CIELAB conversions
│   │   ├── resample.py            area-averaging downsampling
│   │   ├── seeding.py             per-image seeds
│   │   ├── audit.py, report.py    audit sheets and the data report
│   │   └── sheets.py              contact sheets and a process pool
│   ├── grid/                      bilateral grid
│   │   ├── fit.py                 weighted least-squares grid fit
│   │   ├── slice.py               trilinear slicing and the affine render
│   │   ├── guidance.py            thermal guidance map
│   │   ├── upsample.py            bilinear and bilateral guided upsampling
│   │   ├── normalize.py           token standardisation
│   │   └── layout.py              coefficient channels
│   ├── models/
│   │   ├── encoder.py             DINOv3 ViT-S+/16 with LoRA
│   │   ├── cnn_encoder.py         small CNN encoder (ablation)
│   │   ├── velocity.py            transformer with adaLN-Zero and the gated attention bias
│   │   ├── color_head.py          per-patch colour classifier
│   │   ├── refiner.py             local L* refiner
│   │   └── denoiser.py            bounded residual denoiser
│   ├── flow/
│   │   ├── tokens.py              token layout
│   │   ├── targets.py             training targets and token statistics
│   │   ├── loss.py                velocity, render, alignment and colour losses
│   │   ├── trainer.py             training loop, validation and checkpoints
│   │   ├── sampler.py             Euler and midpoint samplers
│   │   ├── render.py              tokens to Lab and RGB
│   │   ├── inference.py           checkpoint loading
│   │   ├── oracle.py              oracle fits of the grid and chroma map
│   │   ├── color_bins.py          a*b* bins and histograms
│   │   └── loaders.py             data loaders and config merging
│   ├── eval/
│   │   ├── metrics.py             PSNR, SSIM, LPIPS, CIEDE2000, colourfulness
│   │   ├── calibration.py         calibration of the spread against the error
│   │   └── visualize.py           comparison grids
│   ├── uncertainty/spread.py      spread of the samples
│   ├── pipeline.py                experiment campaign
│   ├── runlog.py                  W&B, JSONL and CSV logging
│   └── progress.py                progress reporting
├── configs/
│   ├── flow.yaml                  model and training (base)
│   ├── data.yaml                  data pipeline
│   ├── eval.yaml                  evaluation
│   ├── gpu_5090.yaml              training overlay used in the paper
│   ├── abl_regression.yaml        DAWN (direct regressor)
│   ├── abl_*.yaml, correction.yaml    ablations, one overlay each
│   ├── overfit_gpu.yaml           100-pair overfitting run
│   ├── refiner.yaml               stage 2 refiner
│   ├── experiments.yaml           campaign for scripts/run_pipeline.py
│   ├── gpu_probe.yaml, fast.yaml  short probes
│   └── debug.yaml, mps.yaml       small CPU and Apple GPU runs
├── scripts/
│   ├── fetch_dronevehicle.py      download the dataset
│   ├── prepare_dronevehicle.py    statistics, day filter, alignment, deduplication, export
│   ├── audit_alignment.py         alignment audit sheets
│   ├── train_flow.py              train DAWN or DAWN-Flow
│   ├── train_refiner.py           train the refiner
│   ├── evaluate.py                test metrics of a checkpoint
│   ├── infer.py                   RGB output and uncertainty maps for thermal frames
│   ├── check_oracle.py            oracle ceiling of the representation
│   ├── benchmark_latency.py       GMACs and latency per component
│   ├── plot_runs.py               training curves and test plots
│   ├── run_pipeline.py            run the campaign
│   └── smoke_dino.py              encoder smoke test
├── results/                       training logs and evaluation outputs of the paper
│   ├── dawn/                      DAWN, seed 42
│   ├── baseline/                  the released DAWN-Flow run
│   ├── evaluation/                per-pair test metrics of DAWN-Flow
│   ├── overfit/                   100-pair overfitting run
│   ├── refiner/, oracle/          refiner and oracle
│   └── gpu_probe/                 memory and speed probe
├── assets/                        figures of this page
├── pyproject.toml
├── requirements.in
└── LICENSE
```

## Acknowledgements

This work began as a technical report on the original [DAWN](https://github.com/NotArsenic/DAWN) code
base and has since grown into a full paper. That code base keeps its complete development history, and
the code in this repository is derived from it.

## Use of AI tools

AI tools were used as a collaborative coding assistant, for debugging and for copy editing. The idea,
the conceptualisation of the method, the design of the experiments, the analysis and the conclusions
are the authors' own.

## License

The code and weights are released under the Apache 2.0 license (see [LICENSE](LICENSE)). DroneVehicle
is not redistributed and keeps its own terms; please check them with the VisDrone project before use.
The DINOv3 backbone is not part of the weights and is distributed under the
[DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license).

## Citation

```bibtex
@misc{dumbre2026dawn,
  title  = {{DAWN}: Regression and Flow Matching on {LoRA}-Tuned {DINOv3} for Thermal-to-Visible Drone Imagery},
  author = {Dumbre, Chaitanya and Udaseen, Rachit and Baraskar, Trupti},
  year   = {2026}
}
```
