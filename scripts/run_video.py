import argparse
import statistics

from edge_perception.pipeline import run

CONFIG = {"model": "yolo26n.pt", "device": "cpu", "imgsz": 640,
          "conf": 0.1, "tracker": "bytetrack.yaml", "warmup_frames": 10}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run detection + tracking on a video")
    parser.add_argument("--source", required=True, help="path to the video file")
    parser.add_argument("--repeat", type=int, default=1, help="number of runs")
    parser.add_argument("--out", default=None,
                        help="CSV prefix, e.g. results/latency_cpu_4k")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    totals = []
    for i in range(1, args.repeat + 1):
        timer = run(CONFIG, args.source)
        summary = timer.summary()
        totals.append(summary["total"]["mean"])
        if args.out:
            timer.to_csv(f"{args.out}_run{i}.csv")
        print(f"run {i}: {len(timer.frames)} frames")
        for stage, stats in summary.items():
            print(f"  {stage:>6}: mean {stats['mean']:.1f} ms, "
                  f"p95 {stats['p95']:.1f} ms, max {stats['max']:.1f} ms")

    if args.repeat > 1:
        print(f"total over {args.repeat} runs: "
              f"{statistics.mean(totals):.1f} ± {statistics.stdev(totals):.1f} ms")


if __name__ == "__main__":
    main()