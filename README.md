# edge-perception

## Observations

### GPU downclocks under light load (RTX 4070 Laptop)

YOLO26n is too light to keep the RTX 4070 busy: at full clock the GPU is only ~5% utilized,
so the driver drops it into a power-saving state mid-run and per-frame inference latency
roughly doubles (≈9 ms → ≈17 ms).

| Phase | P-state | GPU clock | Power | GPU utilization | Inference / frame |
| --- | --- | --- | --- | --- | --- |
| Idle, before run | P8 | 210 MHz | ~1.8 W | 0% | — |
| Start of video (frames 1–75) | P0 / P3 | 1605 MHz | ~10 W | 4–8% | ~9 ms |
| Rest of video (frames 120–283) | P5 → P8 | 435 → 210 MHz | ~2.5 W | 15–37% | ~17 ms |

**Setup:** MSI laptop, NVIDIA GeForce RTX 4070 Laptop GPU (8 GB), AMD Ryzen AI 9 365,
Windows, Python 3.13, torch 2.14.1 (CUDA 13.0), Ultralytics 8.4.225, input 640×384, batch 1.
Measured with `nvidia-smi --query-gpu=pstate,clocks.gr,power.draw,utilization.gpu --format=csv -l 1`.

**Why it matters:** on a robot, frames also arrive one at a time, so a small model can leave
the accelerator underloaded. Latency must be measured over the whole run (mean and p95),
not taken from the first frames.

### Video decoding and resizing: 4K vs 720p input

The test clip is a vertical phone video (30 FPS, 283 frames). The model always receives
a 384×640 letterboxed input, but OpenCV first decodes the full frame, and Ultralytics then
resizes it inside `model.track()`. Re-encoding the same clip to 720p shows the cost of
pixels the model never uses.

| Source | read (mean) | track (mean) | total (mean) | total (p95) |
| --- | --- | --- | --- | --- |
| 2160×3840 (4K) | 9.8 ± 0.8 ms | 23.6 ± 0.4 ms | 33.4 ± 1.2 ms | 37.6 ms |
| 720×1280 (720p) | 1.3 ± 0.1 ms | 21.1 ± 0.6 ms | 22.5 ± 0.6 ms | 26.0 ms |

Mean ± standard deviation over 3 runs per source; first 10 frames of each run excluded
as warm-up. Setup: AMD Ryzen AI 9 365 (CPU), YOLO26n, PyTorch, imgsz 640, conf 0.1,
laptop on AC power.
Data: `results/latency_cpu_4k_run*.csv`, `results/latency_cpu_720p_run*.csv`.

**Findings**

- Decoding 4K costs ~7× more than 720p (9.8 vs 1.3 ms per frame).
- `track` is ~2.5 ms slower on 4K, well above run-to-run noise: resizing from the source
  resolution to 384×640 happens inside the model's preprocessing step.
- Together, 720p input cuts total latency by a third (33.4 → 22.5 ms, ≈ 30 → 44 FPS).
- Earlier, less controlled runs on the same 4K clip varied by up to ±14%; 
  variation dropped to about ±3%. Measurement conditions matter as much as code.

**Takeaway:** on a robot, the camera should stream at a resolution close to the model input.
Higher source resolution adds latency twice, in decoding and in resizing.