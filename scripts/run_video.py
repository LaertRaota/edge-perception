import argparse
import statistics

import yaml

from edge_perception.pipeline import run


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run detection + tracking on a video")
    parser.add_argument("--source", required=True, help="path to the video file")
    parser.add_argument(
        "--config", default="configs/pipeline.yaml", help="path to the pipeline config"
    )
    parser.add_argument("--repeat", type=int, default=1, help="number of runs")
    parser.add_argument(
        "--out", default=None, help="CSV prefix, e.g. results/latency_cpu_4k"
    )
    parser.add_argument(
        "--show", action="store_true", help="display the video with boxes and trails"
    )
    parser.add_argument(
        "--save", default=None, help="path to the output video, e.g. results/demo.mp4"
    )
    args = parser.parse_args()
    if args.show and args.out:
        parser.error("--show distorts latency, don't combine it with --out")
    return args


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    totals = []
    for i in range(1, args.repeat + 1):
        timer = run(config, args.source, show=args.show, save=args.save)
        summary = timer.summary()
        totals.append(summary["total"]["mean"])
        if args.out:
            timer.to_csv(f"{args.out}_run{i}.csv")
        print(f"run {i}: {len(timer.frames)} frames")
        for stage, stats in summary.items():
            print(
                f"  {stage:>6}: mean {stats['mean']:.1f} ms, "
                f"p95 {stats['p95']:.1f} ms, max {stats['max']:.1f} ms"
            )

    if args.repeat > 1:
        print(
            f"total over {args.repeat} runs: "
            f"{statistics.mean(totals):.1f} ± {statistics.stdev(totals):.1f} ms"
        )


if __name__ == "__main__":
    main()
