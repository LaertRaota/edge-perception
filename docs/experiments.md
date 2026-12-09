YOLO26n, PyTorch, CPU AMD Ryzen AI 9 365, 640×384: inference ≈19.7 ms
YOLO26n, PyTorch, GPU NVIDIA GeForce RTX 4070 Laptop, 640×384: inference ≈ 14.7 ms

P8, 210 MHz, 1.60 W, 0 %
P8, 210 MHz, 1.61 W, 0 %
P8, 210 MHz, 1.62 W, 0 %
P8, 210 MHz, 1.63 W, 0 %
P8, 210 MHz, 1.62 W, 0 %
P8, 210 MHz, 1.61 W, 0 %
P8, 210 MHz, 1.62 W, 0 %
P8, 210 MHz, 1.62 W, 0 %
P8, 210 MHz, 1.62 W, 0 %
P8, 210 MHz, 1.62 W, 0 %
P8, 210 MHz, 1.62 W, 0 %
P0, 1605 MHz, 4.58 W, 0 %
P0, 1605 MHz, 10.69 W, 0 %
P0, 1605 MHz, 11.63 W, 5 %
P4, 1605 MHz, 9.15 W, 4 %
P0, 1605 MHz, 9.85 W, 7 %
P3, 1605 MHz, 10.17 W, 4 %
P5, 480 MHz, 6.08 W, 14 %
P8, 360 MHz, 2.57 W, 13 %
P8, 285 MHz, 2.58 W, 15 %
P8, 240 MHz, 2.48 W, 27 %
P8, 210 MHz, 2.50 W, 27 %
P8, 210 MHz, 2.59 W, 25 %
P8, 210 MHz, 2.50 W, 24 %
P8, 210 MHz, 2.55 W, 20 %
P8, 210 MHz, 2.56 W, 20 %
P8, 210 MHz, 2.17 W, 20 %
P8, 210 MHz, 2.58 W, 20 %
P8, 210 MHz, 2.53 W, 20 %
P8, 210 MHz, 2.51 W, 20 %
P8, 210 MHz, 2.24 W, 20 %
P8, 210 MHz, 2.49 W, 20 %
P8, 210 MHz, 2.20 W, 20 %
P8, 210 MHz, 2.69 W, 20 %
P8, 210 MHz, 2.84 W, 39 %
P8, 210 MHz, 2.51 W, 20 %
P8, 210 MHz, 2.25 W, 1 %
P8, 210 MHz, 2.11 W, 0 %
P8, 210 MHz, 1.70 W, 0 %

### Label readability

**Observation.** The first run with `--show` on the 720p test video drew boxes, track IDs,
trails and per-ID colors correctly, but some labels were hard to read:

- labels of nearby objects overlap (e.g. `#3` and `#25` when two people stand side by side);
- yellow and lime text has almost no contrast against the sand-colored walls.

**Change.** Labels are now drawn on a filled background in the track color, with black text.
If there is no room above the box (object near the top edge), the label is placed inside the box.

**Why it matters.** In a demo the track ID is the main thing the viewer follows.
If the ID can't be read, tracking quality can't be judged from the video.