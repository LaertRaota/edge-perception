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