# Experiment log

Setup unless stated otherwise: MSI laptop, AMD Ryzen AI 9 365, NVIDIA GeForce RTX 4070 Laptop GPU
(8 GB), Windows, laptop on AC power, Python 3.13, torch 2.14.1 (CUDA 13.0), Ultralytics 8.4.225,
YOLO26n, ByteTrack, imgsz 640, batch 1.

---

## 1. Measurement methodology

**Observations.**
- The first frame takes ~1.6 s (model initialization); latency stabilizes after 4–5 frames.
- Single runs differ noticeably from each other (background load, CPU boost behaviour).

**Decisions.**
- First 10 frames are warm-up and excluded from statistics.
- Every configuration is run 3 times; results are reported as mean ± std of the per-run means.
- Besides the mean, p95 and max are reported: a real-time system is limited by its slow frames.
- Sanity check on every table: `read + track ≈ total`.
- Background applications are closed during benchmarks. `--show` cannot be combined with `--out`,
  because displaying frames adds time that does not belong to the pipeline.

---

## 2. GPU power states: a small model underloads the GPU

YOLO26n is too light to keep the RTX 4070 busy: at full clock the GPU is only ~5% utilized,
so the driver drops it into a power-saving state mid-run and per-frame inference latency
roughly doubles (≈9 ms → ≈17 ms).

| Phase | P-state | GPU clock | Power | GPU utilization | Inference / frame |
| --- | --- | --- | --- | --- | --- |
| Idle, before run | P8 | 210 MHz | ~1.8 W | 0% | — |
| Start of video (frames 1–75) | P0 / P3 | 1605 MHz | ~10 W | 4–8% | ~9 ms |
| Rest of video (frames 120–283) | P5 → P8 | 435 → 210 MHz | ~2.5 W | 15–37% | ~17 ms |

Measured with `nvidia-smi --query-gpu=pstate,clocks.gr,power.draw,utilization.gpu --format=csv -l 1`
(source: 4K clip, model input 640×384, one sample per second).
Raw log: `results/gpu_pstates_yolo26n_4k.csv`.

For reference, average inference on the same clip: CPU ≈ 19.7 ms, GPU ≈ 14.7 ms.

**Why it matters:** on a robot, frames also arrive one at a time, so a small model can leave
the accelerator underloaded. Latency must be measured over the whole run (mean and p95),
not taken from the first frames.

---

## 3. Video decoding and resizing: 4K vs 720p input

The test clip is a vertical phone video (30 FPS, 283 frames). The model always receives
a 384×640 letterboxed input, but OpenCV first decodes the full frame, and Ultralytics then
resizes it inside `model.track()`. Re-encoding the same clip to 720p shows the cost of
pixels the model never uses.

| Source | read (mean) | track (mean) | total (mean) | total (p95) |
| --- | --- | --- | --- | --- |
| 2160×3840 (4K) | 9.8 ± 0.8 ms | 23.6 ± 0.4 ms | 33.4 ± 1.2 ms | 37.6 ms |
| 720×1280 (720p) | 1.3 ± 0.1 ms | 21.1 ± 0.6 ms | 22.5 ± 0.6 ms | 26.0 ms |

Mean ± standard deviation over 3 runs per source; first 10 frames of each run excluded
as warm-up. CPU inference, conf 0.1.
Data: `results/latency_cpu_4k_run*.csv`, `results/latency_cpu_720p_run*.csv`.

**Findings**

- Decoding 4K costs ~7× more than 720p (9.8 vs 1.3 ms per frame).
- `track` is ~2.5 ms slower on 4K, well above run-to-run noise: resizing from the source
  resolution to 384×640 happens inside the model's preprocessing step.
- Together, 720p input cuts total latency by a third (33.4 → 22.5 ms, ≈ 30 → 44 FPS).
- Earlier, less controlled runs on the same 4K clip varied by up to ±14%; with background
  applications closed and 3 runs per configuration, variation dropped to about ±3%.
  Measurement conditions matter as much as code.

**Takeaway:** on a robot, the camera should stream at a resolution close to the model input.
Higher source resolution adds latency twice, in decoding and in resizing.

---

## 4. Two confidence thresholds

- `conf: 0.1` — minimum confidence of detections passed to the tracker. ByteTrack uses
  low-confidence boxes (0.1–0.25) only to continue existing tracks, e.g. a partially occluded person.
- `draw_conf: 0.3` — minimum confidence for drawing. Low-confidence boxes are useful to the tracker
  but look like flickering noise on screen.

Trails are updated before the `draw_conf` filter, so they have no gaps when confidence briefly drops.

---

## 5. Label readability

**Observation.** The first run with `--show` on the 720p test video drew boxes, track IDs,
trails and per-ID colors correctly, but some labels were hard to read:

- labels of nearby objects overlap (e.g. `#3` and `#25` when two people stand side by side);
- yellow and lime text has almost no contrast against the sand-colored walls.

**Change.** Labels are now drawn on a filled background in the track color, with black text.
If there is no room above the box (object near the top edge), the label is placed inside the box.
Switchable with `label_background` in `configs/pipeline.yaml`.

**Why it matters.** In a demo the track ID is the main thing the viewer follows.
If the ID can't be read, tracking quality can't be judged from the video.

<!-- TODO: before / after screenshots in results/ -->

---

## 6. Large track IDs (e.g. #6 → #63)

**Observation.** Track IDs grow much faster than the number of visible people.

**Explanation.** IDs come from a global counter and are never reused. They are consumed by
(a) tentative tracks from one-frame false positives, (b) tracks hidden by `draw_conf`,
(c) fragmentation — an object lost for longer than `track_buffer` (30 frames) gets a new ID.
Only (c) is a tracking error.

**Next step.** Log `frame, track_id, box, conf` to CSV and measure track lifetimes: many 1–3 frame
tracks point to (a); a new ID appearing where an old one vanished points to (c).

---

## 7. Missed small / distant people

**Observation.** On the 720p test video several distant people (~30–40 px tall) are not drawn.

**Hypotheses.**
1. Detected, but below `draw_conf` → check with `draw_conf: 0.1`.
2. Detected, but below ByteTrack's `new_track_thresh` (0.25) → never becomes a track.
3. Not detected: after letterboxing to 640 they are ~15–20 px tall, at the limit of a nano model.

**Planned test.** `imgsz` 640 vs 1280: recall on distant objects vs latency.

---

## 8. Fine-tuning on FLIR ADAS v2 thermal

**Data.** FLIR ADAS v2, thermal 640×512. Train 10,742 images, val 1,144 images (48 without
objects). Six road-user classes kept: person, bike, car, motor, bus, truck; rare classes
(<30 boxes) and static infrastructure (light, sign, hydrant) dropped. Boxes clipped to the image.
Val has 12,048 boxes after Ultralytics removed 5 duplicate boxes in one image of the original
annotations.

**Training.** YOLO26n from COCO weights, imgsz 640, batch 16, `time=7`, `patience=20`,
RTX 4070 Laptop (~1.5 min per epoch, ~3 GB GPU memory). Interrupted once and resumed from
`last.pt`. Early stopping at epoch 83, best epoch 63.

**Before vs after** (same val set, same settings; the COCO model was evaluated with labels
remapped to COCO class ids):

| Class | mAP50 before | mAP50 after | mAP50-95 before | mAP50-95 after |
| --- | --- | --- | --- | --- |
| all | 0.257 | 0.603 | 0.152 | 0.374 |
| person | 0.409 | 0.787 | 0.218 | 0.443 |
| bike | 0.269 | 0.490 | 0.146 | 0.298 |
| car | 0.566 | 0.841 | 0.358 | 0.589 |
| motor | 0.129 | 0.710 | 0.064 | 0.384 |
| bus | 0.163 | 0.616 | 0.125 | 0.415 |
| truck | 0.006 | 0.172 | 0.003 | 0.114 |

**Findings.**
- Fine-tuning raises mAP50 2.3× (0.257 → 0.603). The COCO model has reasonable precision (0.46)
  but low recall (0.23): it misses most objects in thermal images (domain shift from RGB).
  After fine-tuning recall is 0.56.
- Truck stays weak (0.17 mAP50): only 829 training boxes, and trucks are easy to confuse
  with cars and buses.
- Motor and truck have fewer than 60 validation boxes, so their AP is noisy.