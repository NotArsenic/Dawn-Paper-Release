<div align="center">

# DAWN: Thermal-to-Visible Translation of Drone Imagery via Bilateral Grids

**Technical Report**

Chaitanya Dumbre, Rachit Udaseen, Trupti Baraskar

School of Computer Science and Engineering, MIT World Peace University, Pune, India

[Weights](https://huggingface.co/Arsenicc/Dawn-technical-report-release) · [Code](https://github.com/NotArsenic/Dawn-technical-report-release)

</div>

![DAWN on four test frames](assets/teaser.jpg)

*From left to right: thermal input, DAWN, one of eight samples of DAWN-Flow, the spread of these samples
in chroma (σ<sub>ab</sub>, brighter is larger) and the photograph. The bottom row is fallback-aligned.
Where the colour is ambiguous, as on the roofs, the spread is large and the two models can choose
different colours. Images from DroneVehicle.*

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
huggingface-cli download Arsenicc/Dawn-technical-report-release dawn.pt dawn_flow.pt --local-dir checkpoints
```

`dawn.pt` is DAWN (seed 42) and `dawn_flow.pt` is DAWN-Flow, the checkpoints evaluated in the report.
Neither includes the DINOv3 backbone.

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

A run takes about 17 GB of GPU memory. Each ablation of DAWN in the report adds one overlay from
`configs/` (`abl_*.yaml`, `correction.yaml`) after `abl_regression.yaml`. `scripts/check_oracle.py`
measures the ceiling of the representation.

## Repository

| path | contents |
|---|---|
| `dawn/` | data pipeline, bilateral grid, models, training, sampling and metrics |
| `configs/` | base configuration (`flow.yaml`, `data.yaml`, `eval.yaml`) and overlays |
| `scripts/` | data preparation, training, evaluation, inference and benchmarks |
| `results/` | training logs and evaluation outputs of the report |

`results/dawn/` holds DAWN (seed 42), `results/baseline/` the released DAWN-Flow run, `results/overfit/`
the 100-pair overfitting run, and `results/refiner/`, `results/oracle/` and `results/evaluation/` the
refiner, the oracle and the per-pair test metrics of DAWN-Flow.

## License

The code and weights are released under the Apache 2.0 license (see [LICENSE](LICENSE)). DroneVehicle
is not redistributed and keeps its own terms; please check them with the VisDrone project before use.
The DINOv3 backbone is not part of the weights and is distributed under the
[DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license).

## Citation

```bibtex
@techreport{dumbre2026dawn,
  title       = {{DAWN}: Thermal-to-Visible Translation of Drone Imagery via Bilateral Grids},
  author      = {Dumbre, Chaitanya and Udaseen, Rachit and Baraskar, Trupti},
  institution = {MIT World Peace University},
  type        = {Technical Report},
  year        = {2026}
}
```
