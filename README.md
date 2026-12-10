# edge-perception

Real-time object detection and tracking on regular and thermal video, measured per pipeline stage
and optimized for CPU / edge hardware.

<!-- TODO: demo GIF here (stage 2: thermal video with boxes and track IDs) -->

## Status

| Stage | What | Status |
| --- | --- | --- |
| 1 | Detection + tracking pipeline, per-stage latency, visualization | ✅ core done · latency plot and tracker comparison pending |
| 2 | Fine-tuning YOLO on FLIR ADAS v2 thermal data | 🚧 in progress |
| 3 | Preprocessing (CLAHE, denoising) and camera calibration | ⏳ planned |
| 4 | Export to ONNX / OpenVINO FP32 and INT8, accuracy vs latency | ⏳ planned |

## Pipeline

```
video → read → detect + track (YOLO26n + ByteTrack) → draw → write / show
```

Every stage is timed separately with `StageTimer`; warm-up frames are excluded from statistics.

## Quick start

```bash
git clone https://github.com/LaertRaota/edge-perception.git
cd edge-perception
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1    Linux/macOS: source .venv/bin/activate

# 1. PyTorch for your hardware (CUDA 13.0 example; use /whl/cpu for CPU only)
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
# 2. everything else
python -m pip install -r requirements.txt
python -m pip install -e .

python scripts/run_video.py --source path/to/video.mp4 --show
```

## Usage

```bash
# live window with boxes, IDs and trails (press q to quit)
python scripts/run_video.py --source video.mp4 --show

# save the annotated video
python scripts/run_video.py --source video.mp4 --save results/demo.mp4

# latency benchmark: 3 runs, per-frame CSV for each run
python scripts/run_video.py --source video.mp4 --repeat 3 --out results/latency_cpu_720p
```

| Flag | Meaning |
| --- | --- |
| `--source` | input video file |
| `--config` | pipeline config, default `configs/pipeline.yaml` |
| `--repeat` | number of benchmark runs (mean ± std is printed) |
| `--out` | CSV prefix for per-frame latency |
| `--show` | display the annotated video (not allowed together with `--out`) |
| `--save` | write the annotated video to a file |

All model, tracker and drawing settings live in [`configs/pipeline.yaml`](configs/pipeline.yaml).

## Results — stage 1 (YOLO26n, imgsz 640, batch 1)

CPU: AMD Ryzen AI 9 365. Mean ± std over 3 runs, first 10 frames excluded as warm-up.

| Source | read, ms | track, ms | total, ms | total p95, ms |
| --- | --- | --- | --- | --- |
| 2160×3840 (4K) | 9.8 ± 0.8 | 23.6 ± 0.4 | 33.4 ± 1.2 | 37.6 |
| 720×1280 (720p) | 1.3 ± 0.1 | 21.1 ± 0.6 | 22.5 ± 0.6 | 26.0 |

<!-- TODO: ByteTrack vs BoT-SORT (stage 1, step 9) -->
<!-- TODO: latency plot from scripts/plot_latency.py -->

**Key findings**

- **Source resolution costs twice:** 4K adds ~8.5 ms to decoding and ~2.5 ms to resizing inside
  the model's preprocessing. Streaming 720p cuts total latency by a third (≈ 30 → 44 FPS).
- **A small model can underload the GPU:** on an RTX 4070 Laptop, YOLO26n keeps the GPU ~5% busy,
  the driver drops it into a power-saving state mid-run, and inference time roughly doubles
  (≈ 9 → 17 ms). Latency has to be measured over the whole run, not on the first frames.
- **Two confidence thresholds:** `conf: 0.1` feeds low-confidence boxes to ByteTrack so tracks
  survive occlusions; `draw_conf: 0.3` only controls what is shown.

Methodology, raw data and details: [docs/experiments.md](docs/experiments.md).

## Results — stage 2 (fine-tuning on FLIR ADAS v2 thermal)

| Model | mAP50 | mAP50-95 | Recall |
| --- | --- | --- | --- |
| YOLO26n, COCO weights | 0.257 | 0.152 | 0.229 |
| YOLO26n, fine-tuned on FLIR | **0.603** | **0.374** | **0.555** |

The COCO model misses most objects in thermal images; fine-tuning on 10.7k thermal frames
raises mAP50 2.3×. Per-class results: [docs/experiments.md](docs/experiments.md).

## Project structure

```
configs/            pipeline and dataset configs
src/edge_perception/
  pipeline.py       read → track → draw → write loop
  draw.py           boxes, labels, track trails
  metrics.py        StageTimer: per-stage latency, mean / p95 / max, CSV
scripts/run_video.py  command-line entry point
tests/              pytest unit tests
results/            latency CSVs and plots
docs/experiments.md experiment log
```

## Tests

```bash
python -m pytest -q
```

## Data and license

- FLIR ADAS v2 is used for research and is **not** redistributed in this repository.
- Ultralytics YOLO is AGPL-3.0, so this project is released under AGPL-3.0 as well.