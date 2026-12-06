"""Command-line interface: ``lunar-odometry <command>``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from lunar_odometry import experiments, pipeline, viz
from lunar_odometry.camera import Camera
from lunar_odometry.features import select_features, trackability
from lunar_odometry.frames import FrameSequence
from lunar_odometry.trackers import TRACKERS, TrackerSettings, make_tracker


def _progress(label: str):
    started = time.perf_counter()

    def report(done: int, total: int, tracks: int) -> None:
        if done % 20 == 0 or done == total:
            print(f"  [{label}] {done}/{total} pairs, {tracks} tracks in the last one, "
                  f"{time.perf_counter() - started:.0f} s", flush=True)
    return report


def _tracks(args, sequence, name, out, shared_points=None):
    """Tracks for one tracker, reusing the cached file when it matches the request."""
    cache = out / f"tracks_{name}.npz"
    wanted = sequence.pairs(args.first, args.last)
    if cache.exists() and not args.fresh:
        tracks, shape, scale = pipeline.load_tracks(cache)
        if scale == args.scale and list(tracks) == wanted:
            print(f"  [{name}] reusing {cache}")
            return tracks, shape
    tracks = pipeline.track_sequence(sequence, make_tracker(name), TrackerSettings(),
                                     args.first, args.last, _progress(name), shared_points)
    shape = sequence.load(wanted[0][0]).shape
    pipeline.save_tracks(cache, tracks, shape, args.scale)
    return tracks, shape


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _print_summary(summary: dict) -> None:
    unit, clock = summary["length_unit"], summary["time_unit"]
    print(f"  altitude   {summary['start_altitude']:,.0f} -> {summary['end_altitude']:,.1f} {unit}")
    print(f"  duration   {summary['duration']:.0f} {clock} "
          f"({summary['long_interval_steps']} steps span two frame intervals)")
    print(f"  travel     {summary['horizontal_travel']:,.0f} {unit} over ground")
    print(f"  top speed  {summary['max_descent_speed']:.1f} {unit}/{clock} downward")


# ------------------------------------------------------------------------------ commands

def run(args) -> None:
    """Track the whole sequence with one tracker and reconstruct the flight."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sequence = FrameSequence(args.frames, args.scale)
    camera = Camera.from_json(args.camera) if args.camera else Camera()
    print(f"tracking {len(sequence.pairs(args.first, args.last))} frame pairs with the "
          f"{args.tracker} tracker")
    tracks, shape = _tracks(args, sequence, args.tracker, out)
    motion = pipeline.estimate_motion(tracks, pipeline.image_centre(shape))
    flight = pipeline.fly(motion, camera, args.scale)

    pipeline.save_motion_csv(out / "motion.csv", motion)
    flight.save_csv(out / "trajectory.csv")
    _write_json(out / "summary.json", flight.summary())
    viz.plot_motion(motion, out / "motion.png")
    viz.plot_flight(flight, out / "flight.png")
    if flight.has_ground_track:
        viz.plot_trajectory_3d(flight, out / "trajectory_3d.png")
    if args.gif:
        viz.save_descent_gif(sequence, tracks, flight, out / "descent.gif")
    _print_summary(flight.summary())
    print(f"results written to {out}/")


def compare(args) -> None:
    """Reconstruct the flight once per tracker, on identical features."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sequence = FrameSequence(args.frames, args.scale)
    camera = Camera.from_json(args.camera) if args.camera else Camera()
    settings = TrackerSettings()
    cached = all((out / f"tracks_{name}.npz").exists() for name in TRACKERS) and not args.fresh
    shared = None
    if not cached:
        print("selecting features")
        shared = {a: select_features(sequence.load(a), settings.max_points,
                                     settings.feature_radius, settings.min_distance)
                  for a, _ in sequence.pairs(args.first, args.last)}
    flights, table = {}, {}
    for name in TRACKERS:
        tracks, shape = _tracks(args, sequence, name, out, shared)
        motion = pipeline.estimate_motion(tracks, pipeline.image_centre(shape))
        flights[name] = pipeline.fly(motion, camera, args.scale)
        table[name] = {**flights[name].summary(),
                       "median_inlier_fraction": float(np.median([m.inlier_fraction for m in motion])),
                       "median_residual_px": float(np.median([m.median_residual for m in motion]))}
    _write_json(out / "comparison.json", table)
    viz.plot_altitude_comparison(flights, out / "altitude_comparison.png")
    print(f"{'tracker':<12} {'end altitude':>13} {'travel':>10} {'fit residual':>13}")
    for name, row in table.items():
        print(f"{name:<12} {row['end_altitude']:>11.1f} {row['length_unit']:<1} "
              f"{row['horizontal_travel']:>8.0f} {row['length_unit']:<1} "
              f"{row['median_residual_px']:>10.2f} px")
    print(f"results written to {out}/")


def pair(args) -> None:
    """Compare the three trackers on a single frame pair."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sequence = FrameSequence(args.frames, args.scale)
    image0, image1 = sequence.load(args.a), sequence.load(args.b)
    points, results, statistics = experiments.compare_trackers_on_pair(image0, image1)
    stem = f"pair_{args.a}_{args.b}"
    viz.plot_tracker_comparison(image0, points, results, out / f"{stem}.png",
                                f"Frames {args.a} to {args.b}")
    _write_json(out / f"{stem}.json", statistics)
    for name, row in statistics.items():
        print(f"  {name:<12} mean {row['mean_displacement_px']:6.2f} px, "
              f"{row['lost_fraction']:.0%} lost")


def features(args) -> None:
    """Show the features selected in one frame and the score they come from."""
    out = Path(args.out)
    sequence = FrameSequence(args.frames, args.scale)
    settings = TrackerSettings()
    image = sequence.load(args.frame)
    points = select_features(image, settings.max_points, settings.feature_radius,
                             settings.min_distance)
    path = viz.plot_features(image, points, trackability(image, settings.feature_radius),
                             out / f"features_{args.frame}.png", f"Frame {args.frame}")
    print(f"{len(points)} features, figure at {path}")


def convergence(args) -> None:
    """Measure flow error against the size of a known synthetic shift."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    image = FrameSequence(args.frames, args.scale).load(args.frame)
    shifts, errors = experiments.convergence_sweep(image)
    viz.plot_convergence(shifts, errors, out / "convergence.png")
    _write_json(out / "convergence.json",
                {"shift_px": shifts.tolist(), **{k: v.tolist() for k, v in errors.items()}})
    print(f"{'shift (px)':>10} {'one-step':>10} {'iterative':>10}")
    for k, shift in enumerate(shifts):
        print(f"{shift:>10.2f} {errors['one-step'][k]:>10.3f} {errors['iterative'][k]:>10.3f}")


# ---------------------------------------------------------------------------------- main

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lunar-odometry",
        description="Recover a lander's trajectory from its descent-camera images.")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--frames", default="data/frames", help="directory of numbered frames")
    common.add_argument("--scale", type=float, default=0.25,
                        help="resize factor applied to every frame (default 0.25)")
    common.add_argument("--out", default="results", help="output directory")
    span = argparse.ArgumentParser(add_help=False)
    span.add_argument("--camera", default="configs/change5_lcam.json",
                      help="camera constants (JSON); pass '' for a relative reconstruction")
    span.add_argument("--first", type=int, help="first frame to use")
    span.add_argument("--last", type=int, help="last frame to use")
    span.add_argument("--fresh", action="store_true", help="ignore cached tracks")

    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run", parents=[common, span], help=run.__doc__)
    p.add_argument("--tracker", choices=TRACKERS, default="sift-guided")
    p.add_argument("--gif", action="store_true", help="also render an animated summary")
    p.set_defaults(handler=run)
    p = commands.add_parser("compare", parents=[common, span], help=compare.__doc__)
    p.set_defaults(handler=compare)
    p = commands.add_parser("pair", parents=[common], help=pair.__doc__)
    p.add_argument("a", type=int)
    p.add_argument("b", type=int)
    p.set_defaults(handler=pair)
    p = commands.add_parser("features", parents=[common], help=features.__doc__)
    p.add_argument("frame", type=int)
    p.set_defaults(handler=features)
    p = commands.add_parser("convergence", parents=[common], help=convergence.__doc__)
    p.add_argument("--frame", type=int, default=300)
    p.set_defaults(handler=convergence)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.handler(args)
    except (FileNotFoundError, KeyError) as problem:
        print(f"error: {problem}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
