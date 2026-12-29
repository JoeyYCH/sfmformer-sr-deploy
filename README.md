# SFMformer-SR Deploy

Deployment of **SFMformer** — a lightweight Transformer (0.97M to 0.99M parameters, depending on the scale) for single-image super-resolution. Runs on a GPU (Windows/Linux) or CPU-only on edge devices such as the Raspberry Pi 5; the same code auto-selects the device.

This repository is the inference / deployment interface for the main SFMformer project: [JoeyYCH/SFMformer](https://github.com/JoeyYCH/SFMformer). See that repo for the training code, full benchmark results, and the paper.


## Install

PyTorch first — pick the build for your machine:

```bash
# GPU (Windows / Linux with an NVIDIA card)
pip install torch torchvision

# Raspberry Pi / CPU-only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Then the rest:

```bash
pip install -r requirements.txt
```

## Pretrained weights

Download the weights from the release [v1.1-neurocomputing](https://github.com/JoeyYCH/SFMformer/releases/tag/v1.1-neurocomputing) of the main repository and save them under `experiments/pretrained_models/` with these names (create the folder if it does not exist):

| Release file | Save as |
|:--|:--|
| `SFMformer_x2.pth` | `101_SFMformer_SRx2_scratch.pth` |
| `SFMformer_x3.pth` | `102_SFMformer_SRx3_finetune.pth` |
| `SFMformer_x4.pth` | `103_SFMformer_SRx4_finetune.pth` |

## Usage

### Inference (just run)

GUI — load an image, pick a scale, run:

```bash
python sfm_gui.py
```

Command line, single image or a folder:

```bash
python inference_pi.py -i input.png --scale 4 -o output/
python inference_pi.py -i ./my_images/ --scale 2
```

### Benchmark (PSNR / SSIM)

To reproduce the table you first need the test sets **in place**. Download Set5 / Set14 / BSD100 / Urban100 / Manga109 from the link in the [Testing section of PFT-SR](https://github.com/CVL-UESTC/PFT-SR#testing) and unpack `TestDataSR.zip` into `datasets/`. BSD100 is stored in the folder `B100`, and each LR image must have the same file name as its HR image:

```
datasets/TestDataSR/
├── HR/{Set5,Set14,B100,Urban100,Manga109}/{x2,x3,x4}/
└── LR/LRBI/{Set5,Set14,B100,Urban100,Manga109}/{x2,x3,x4}/
```

Then run:

```bash
python test_pi.py --scale 2 --benchmark Set5
python test_pi.py --scale 4 --benchmark Urban100
```

For BSD100, use `--benchmark B100`. (The GUI also has a built-in **Benchmark** panel that does the same once the datasets are in place.)

### Raspberry Pi 5 benchmark (Table 9 of the paper)

`benchmark_pi.py` measures the runtime and the peak memory of SFMformer and the retrained PFT-light at ×4. For PFT-light, also download `ablation_baseline_PFT-light_retrained_x4.pth` from the same release and keep its name.

```bash
python benchmark_pi.py --model sfm --dataset Set5 --out results/pi5.jsonl
python benchmark_pi.py --model pft --dataset Set5 --out results/pi5.jsonl
```

Run each model and dataset in its own process, because the peak memory is that of the process. The recorded outputs behind Table 9 are in `benchmarks/pi5_x4.jsonl`, and `python benchmark_pi.py --summary benchmarks/pi5_x4.jsonl` prints the averages.

## Repository Structure

```
sfmformer-sr-deploy/
├── sfm_gui.py                      # interactive GUI (inference + benchmark)
├── inference_pi.py                 # CLI inference (single image / folder)
├── test_pi.py                      # CLI PSNR/SSIM benchmark
├── benchmark_pi.py                 # runtime and memory on the Raspberry Pi 5
├── benchmarks/pi5_x4.jsonl         # recorded outputs of benchmark_pi.py
├── basicsr/archs/
│   ├── sfmformer_arch.py           # model definition
│   ├── pft_arch.py                 # PFT-light, used by benchmark_pi.py
│   ├── sfmformer_cpu_ops.py        # CPU fallbacks for the custom ops
│   ├── idynamicdwconv_util.py      # dynamic depth-wise conv
│   └── arch_util.py
├── experiments/pretrained_models/  # 101_x2 / 102_x3 / 103_x4 .pth
├── requirements.txt
└── LICENSE.txt
```

## Citation

The paper is under review. Citation information will be added after publication.

## License

Apache-2.0 — see `LICENSE.txt`.