# DAWN: Thermal-to-Visible Translation of Drone Imagery via Bilateral Grids

Code and training logs for the DAWN technical report. The weights are on Hugging Face at
[Arsenicc/Dawn-technical-report-release](https://huggingface.co/Arsenicc/Dawn-technical-report-release).

DAWN translates a daytime thermal frame from a drone into the corresponding colour photograph. It
represents lightness as an affine bilateral grid over thermal intensity and predicts only the grid
coefficients and a low-resolution a\*b\* map, in one pass of a 7.8M-parameter transformer on
LoRA-adapted DINOv3 features. The output is rendered in CIELAB. DAWN-Flow is the same network trained
as a rectified flow, which gives per-pixel uncertainty from the spread of its samples.

## Results

781 box-aligned DroneVehicle test pairs, mean over three training seeds for our models. Time per frame
on an RTX 5090 (batch size 1, bf16).

| method | L\* PSNR (dB) | CIEDE2000 | ms |
|---|---|---|---|
| pix2pix | 18.56 | 10.92 | 1.24 |
| DAWN-Flow (K = 8) | 20.01 ± 0.05 | 8.37 ± 0.06 | 15.65 |
| DAWN | 20.48 ± 0.05 | 7.84 ± 0.03 | 11.02 |
| grid fitted to the photographs | 24.45 | 3.62 | |

## Installation

Install PyTorch for your CUDA version first, then the package. An RTX 50-series card needs a CUDA 12.8
build.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

The DINOv3 ViT-S+/16 weights are downloaded by timm on first use and are covered by their own licence.

## Data

DroneVehicle is not redistributed here. The scripts download the archives from the Hugging Face Hub,
then select daytime pairs, align them, remove near-duplicates across splits and write 5,385 aligned
pairs with their manifests to `data/`.

```bash
python scripts/fetch_dronevehicle.py
python scripts/prepare_dronevehicle.py all
```

## Weights

```bash
huggingface-cli download Arsenicc/Dawn-technical-report-release --local-dir checkpoints
```

`dawn.pt` is DAWN (seed 42) and `dawn_flow.pt` is DAWN-Flow. Neither includes the DINOv3 backbone.

## Evaluation and inference

```bash
python scripts/evaluate.py --checkpoint checkpoints/dawn.pt --split test_pairs --device cuda
python scripts/infer.py --checkpoint checkpoints/dawn_flow.pt --input path/to/thermal --device cuda
```

`infer.py` writes the RGB output and, for DAWN-Flow, the L\* and a\*b\* spread maps. DAWN gives a single
deterministic output, so run it with `--samples 1`.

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
`configs/` (`abl_*.yaml`, `correction.yaml`) after `abl_regression.yaml`. `scripts/check_oracle.py` measures the
ceiling of the representation and `scripts/benchmark_latency.py` the cost per component.

## Training logs

`results/` holds the logs and evaluation outputs behind the report: `dawn/` (DAWN, seed 42),
`baseline/` (the released DAWN-Flow run), `overfit/` (the 100-pair overfitting run), `refiner/`,
`oracle/` and `evaluation/` (per-pair test metrics of DAWN-Flow).

## Citation

```bibtex
@techreport{dumbre2026dawn,
  title  = {{DAWN}: Thermal-to-Visible Translation of Drone Imagery via Bilateral Grids},
  author = {Dumbre, Chaitanya and Udaseen, Rachit and Baraskar, Trupti},
  institution = {MIT World Peace University},
  year   = {2026}
}
```

## License

Apache 2.0. See [LICENSE](LICENSE).
