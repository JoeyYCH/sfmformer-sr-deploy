"""Runtime and peak memory on the Raspberry Pi 5 (Table 9 of the paper, x4).

  python benchmark_pi.py --model sfm --dataset Set5 --out results/pi5.jsonl
  python benchmark_pi.py --summary results/pi5.jsonl

FP32, four CPU threads, one warm-up image. The time of one image covers the tiled
inference and not the file reading. The peak memory is the maximum resident set
size of the process, so every model and dataset needs its own run.
"""
import argparse
import collections
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from test_pi import (SFMFORMER_LIGHT_CONFIG, calculate_psnr, img2tensor, load_state_dict_flexibly,
                     patchwise_test, tensor2img)

ROOT = Path(__file__).parent
WEIGHTS = {'sfm': '103_SFMformer_SRx4_finetune.pth', 'pft': 'ablation_baseline_PFT-light_retrained_x4.pth'}


def temperature():
    try:
        out = subprocess.check_output(['vcgencmd', 'measure_temp']).decode()
        return float(out.split('=')[1].split("'")[0])
    except Exception:
        return None


def peak_memory_mb():
    try:
        import resource  # Linux only
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except ImportError:
        return None


def summary(path):
    groups = collections.defaultdict(list)
    for line in open(path, encoding='utf-8'):
        r = json.loads(line)
        groups[r['dataset'], r['model']].append(r)
    for (dataset, model), rows in groups.items():
        memory = [r['maxrss_mb'] for r in rows if r['maxrss_mb'] is not None]
        peak = f'{max(memory) / 1024:.2f} GB' if memory else 'n/a'
        print(f"{dataset:9s} {model}  n={len(rows):3d}  {np.mean([r['time_s'] for r in rows]):6.2f} s per image  "
              f"peak {peak}  PSNR-Y {np.mean([r['psnr_y'] for r in rows]):.2f} dB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['sfm', 'pft'])
    ap.add_argument('--dataset', choices=['Set5', 'Set14', 'B100', 'Urban100', 'Manga109'])
    ap.add_argument('--out', help='JSON Lines file; new results are appended')
    ap.add_argument('--limit', type=int, default=0, help='use only the first images')
    ap.add_argument('--summary', help='print the averages of a result file and exit')
    a = ap.parse_args()
    if a.summary:
        return summary(a.summary)
    if not (a.model and a.dataset and a.out):
        ap.error('--model, --dataset, and --out are required')

    torch.set_num_threads(4)
    cfg = dict(SFMFORMER_LIGHT_CONFIG)
    if a.model == 'sfm':
        from basicsr.archs.sfmformer_arch import SFMformer
        net = SFMformer(upscale=4, **cfg)
    else:
        from basicsr.archs.pft_arch import PFT
        cfg.pop('use_ups')
        net = PFT(upscale=4, **cfg)
    load_state_dict_flexibly(net, str(ROOT / 'experiments' / 'pretrained_models' / WEIGHTS[a.model]))
    net.eval()
    params = sum(p.numel() for p in net.parameters())

    data = ROOT / 'datasets' / 'TestDataSR'
    lr_dir, hr_dir = data / 'LR' / 'LRBI' / a.dataset / 'x4', data / 'HR' / a.dataset / 'x4'
    files = sorted(lr_dir.glob('*.png'))
    if a.limit:
        files = files[:a.limit]

    def run(path):
        lr = np.array(Image.open(path).convert('RGB'))
        start = time.perf_counter()
        with torch.inference_mode():
            sr = patchwise_test(net, img2tensor(lr), scale=4)
        return lr, sr, time.perf_counter() - start

    run(files[0])  # warm-up
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'a', encoding='utf-8') as out:
        for f in files:
            lr, sr, seconds = run(f)
            hr = np.array(Image.open(hr_dir / f.name).convert('RGB'))
            sr = tensor2img(sr)
            h, w = min(sr.shape[0], hr.shape[0]), min(sr.shape[1], hr.shape[1])
            psnr = calculate_psnr(sr[:h, :w], hr[:h, :w], crop_border=4, test_y_channel=True)
            out.write(json.dumps(dict(
                model=a.model, params=params, dataset=a.dataset, image=f.name, lr=list(lr.shape[:2]),
                time_s=seconds, psnr_y=psnr, maxrss_mb=peak_memory_mb(), temp_c=temperature(),
                torch=torch.__version__)) + '\n')
            out.flush()
            print(a.model, a.dataset, f.name, round(seconds, 2), round(psnr, 3), flush=True)


if __name__ == '__main__':
    main()
