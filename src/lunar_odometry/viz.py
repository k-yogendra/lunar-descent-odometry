"""Figures. Every function writes one image file and returns its path."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
TRACKER_COLOURS = {"one-step": BLUE, "iterative": ORANGE, "sift-guided": AQUA}
OVERLAY, OVERLAY_FAILED = "#ffd21f", "#ff5a5f"        # marks drawn on top of grey imagery


@contextmanager
def _style():
    with plt.rc_context({
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "lines.linewidth": 2.0, "legend.frameon": False,
        "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }):
        yield


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _show_image(ax, image, title=None):
    ax.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_axis_off()
    if title:
        ax.set_title(title)


def _end_label(ax, x, y, text, colour, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", color=INK,
                va="center", fontsize=9, annotation_clip=False)
    ax.plot([x], [y], "o", ms=5, color=colour, mec="white", mew=1.5, clip_on=False, zorder=5)


# ------------------------------------------------------------------------------ tracking

def plot_features(image, points, scores, path, title="Selected features"):
    """The frame with its selected features, next to the trackability map they come from."""
    with _style():
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
        _show_image(axes[0], image, f"{title} ({len(points)} points)")
        axes[0].scatter(points[:, 0], points[:, 1], s=14, facecolors="none",
                        edgecolors=OVERLAY, linewidths=1.0)
        shown = axes[1].imshow(np.log10(np.maximum(scores, 1e-6)), cmap="Blues",
                               interpolation="nearest")
        axes[1].set_axis_off()
        axes[1].set_title("Trackability: smaller eigenvalue of the structure tensor")
        bar = fig.colorbar(shown, ax=axes[1], shrink=0.8, pad=0.02)
        bar.set_label("log10 score")
        bar.outline.set_visible(False)
        return _save(fig, path)


def plot_tracker_comparison(image, points, results, path, title=""):
    """One panel per tracker: every point's motion vector, failed tracks marked.

    ``results`` maps a tracker name to ``(tracked, valid)``.
    """
    with _style():
        fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4.1),
                                 constrained_layout=True)
        for ax, (name, (tracked, valid)) in zip(np.atleast_1d(axes), results.items()):
            moved = np.linalg.norm(tracked - points, axis=1)[valid]
            mean = moved.mean() if len(moved) else float("nan")
            _show_image(ax, image, f"{name}: mean {mean:.1f} px, {np.mean(~valid):.0%} lost")
            ax.quiver(points[valid, 0], points[valid, 1], (tracked - points)[valid, 0],
                      (tracked - points)[valid, 1], color=OVERLAY, angles="xy",
                      scale_units="xy", scale=1, width=0.004, headwidth=4)
            ax.scatter(points[~valid, 0], points[~valid, 1], marker="x", s=22,
                       color=OVERLAY_FAILED, linewidths=1.2)
        if title:
            fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
        return _save(fig, path)


def plot_convergence(shifts, errors, path):
    """Flow error against the size of a known synthetic shift, per tracker."""
    with _style():
        fig, ax = plt.subplots(figsize=(7, 4.2), constrained_layout=True)
        ax.plot(shifts, shifts, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.annotate("error = shift\n(no motion found)", (shifts[-3], shifts[-3]),
                    xytext=(-8, 6), textcoords="offset points", ha="right", color=MUTED,
                    fontsize=9)
        for name, values in errors.items():
            colour = TRACKER_COLOURS[name]
            ax.plot(shifts, values, color=colour, marker="o", ms=4, label=name)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("true shift (px)")
        ax.set_ylabel("mean flow error (px)")
        ax.set_title("Lucas-Kanade loses motion beyond a few pixels")
        ax.legend(loc="upper left")
        return _save(fig, path)


# -------------------------------------------------------------------------------- motion

def plot_motion(motion, path):
    """Zoom, rotation and shift of every frame pair, as three stacked panels."""
    frame = np.array([m.frame for m in motion])
    with _style():
        fig, axes = plt.subplots(3, 1, figsize=(9, 6.6), sharex=True, constrained_layout=True)
        axes[0].plot(frame, [100 * (m.model.zoom - 1) for m in motion], color=BLUE)
        axes[0].set_ylabel("zoom - 1 (%)")
        axes[0].set_title("Image motion per frame pair")
        axes[1].plot(frame, [np.degrees(m.model.rotation) for m in motion], color=BLUE)
        axes[1].set_ylabel("rotation (deg)")
        for index, (label, colour) in enumerate((("shift x", BLUE), ("shift y", ORANGE))):
            values = [m.model.shift[index] for m in motion]
            axes[2].plot(frame, values, color=colour, label=label)
        axes[2].set_ylabel("shift (px)")
        axes[2].set_xlabel("frame")
        axes[2].legend(loc="upper right", ncols=2)
        return _save(fig, path)


def plot_flight(flight, path):
    """Altitude and the three velocity components against time."""
    middle = (flight.times[:-1] + flight.times[1:]) / 2
    with _style():
        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, constrained_layout=True)
        axes[0].plot(flight.times, flight.altitude, color=BLUE)
        axes[0].set_yscale("log")
        axes[0].set_ylabel(f"altitude ({flight.length_unit}, log scale)")
        axes[0].set_title("Reconstructed descent")
        for index, (label, colour) in enumerate((("vX", BLUE), ("vY", ORANGE), ("vZ", AQUA))):
            axes[1].plot(middle, flight.velocities[:, index], color=colour, label=label)
        axes[1].axhline(0, color=MUTED, lw=0.8)
        axes[1].set_ylabel(f"velocity ({flight.length_unit}/{flight.time_unit})")
        axes[1].set_xlabel(f"time ({flight.time_unit})")
        axes[1].legend(loc="lower right", ncols=3)
        return _save(fig, path)


def plot_trajectory_3d(flight, path):
    """The descent path in the world frame, with its shadow on the ground."""
    x, y, z = flight.positions.T
    with _style():
        fig = plt.figure(figsize=(7, 6), constrained_layout=True)
        ax = fig.add_subplot(projection="3d")
        ax.plot(x, y, np.zeros_like(z), color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.plot(x, y, z, color=BLUE)
        ax.scatter(x[[0, -1]], y[[0, -1]], z[[0, -1]], color=[BLUE, ORANGE], s=30,
                   depthshade=False)
        ax.text(x[0], y[0], z[0], f"  frame {flight.frames[0]}", color=INK, fontsize=9)
        ax.text(x[-1], y[-1], z[-1], f"touchdown, frame {flight.frames[-1]}  ", color=INK,
                fontsize=9, ha="right", va="top")
        # Same span on X and Y, so the ground track is not stretched sideways.
        half = max(np.ptp(x), np.ptp(y)) / 2
        ax.set_xlim(x.mean() - half, x.mean() + half)
        ax.set_ylim((y.min() + y.max()) / 2 - half, (y.min() + y.max()) / 2 + half)
        unit = flight.length_unit
        ax.set_xlabel(f"X ({unit})")
        ax.set_ylabel(f"Y ({unit})")
        ax.set_zlabel(f"Z ({unit})")
        ax.set_title("3D trajectory of the lander")
        ax.view_init(elev=22, azim=-58)
        return _save(fig, path)


def plot_altitude_comparison(flights, path):
    """Altitude profiles reconstructed from different trackers, on one log axis."""
    with _style():
        fig, ax = plt.subplots(figsize=(8, 4.4), constrained_layout=True)
        nudge = {"one-step": 7, "iterative": -7}
        for name, flight in flights.items():
            colour = TRACKER_COLOURS[name]
            ax.plot(flight.frames, flight.altitude, color=colour, label=name)
            _end_label(ax, flight.frames[-1], flight.altitude[-1],
                       f"{name}: {flight.altitude[-1]:.0f} {flight.length_unit}", colour,
                       nudge.get(name, 0))
        unit = next(iter(flights.values())).length_unit
        ax.set_yscale("log")
        ax.set_xlabel("frame")
        ax.set_ylabel(f"altitude ({unit}, log scale)")
        ax.set_title("Same frames, same features: only the tracker differs")
        ax.legend(loc="lower left")
        return _save(fig, path)


# ----------------------------------------------------------------------------- animation

def save_descent_gif(sequence, tracks, flight, path, every=2, width=720, frame_ms=90):
    """Animated summary: the camera view with its tracks, beside the altitude so far."""
    frames = []
    with _style():
        for (a, b), (points0, points1) in list(sorted(tracks.items()))[::every]:
            step = int(np.flatnonzero(flight.frames == b)[0])
            fig, (view, chart) = plt.subplots(1, 2, figsize=(9, 3.4), width_ratios=(1.25, 1),
                                              constrained_layout=True)
            _show_image(view, sequence.load(a), f"Descent camera, frame {a}")
            view.quiver(points0[:, 0], points0[:, 1], *(points1 - points0).T, color=OVERLAY,
                        angles="xy", scale_units="xy", scale=1, width=0.004, headwidth=4)
            chart.plot(flight.times, flight.altitude, color=GRID)
            chart.plot(flight.times[:step + 1], flight.altitude[:step + 1], color=BLUE)
            chart.plot(flight.times[step], flight.altitude[step], "o", ms=6, color=BLUE,
                       mec="white", mew=1.5)
            chart.set_yscale("log")
            chart.set_xlabel(f"time ({flight.time_unit})")
            chart.set_ylabel(f"altitude ({flight.length_unit})")
            speed = -flight.velocities[step - 1, 2]
            chart.set_title(f"{flight.altitude[step]:,.0f} {flight.length_unit}"
                            f"   descending {speed:.1f} {flight.length_unit}/{flight.time_unit}")
            fig.canvas.draw()
            picture = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
            plt.close(fig)
            height = round(picture.height * width / picture.width)
            frames.append(picture.resize((width, height), Image.Resampling.LANCZOS))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    palette = frames[len(frames) // 2].quantize(colors=128, dither=Image.Dither.NONE)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=frame_ms, loop=0,
                   optimize=True)
    return path
