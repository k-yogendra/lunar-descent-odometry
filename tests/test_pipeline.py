import json

import numpy as np
import pytest
from PIL import Image

from conftest import make_texture, warp_similarity
from lunar_odometry import pipeline
from lunar_odometry.camera import Camera
from lunar_odometry.cli import main
from lunar_odometry.frames import FrameSequence, load_gray
from lunar_odometry.trackers import make_tracker

ZOOM, SHIFT = 1.04, (1.5, -1.0)                    # per-frame motion of the synthetic descent


@pytest.fixture(scope="module")
def frames_dir(tmp_path_factory):
    """Six frames of a camera descending over a synthetic surface."""
    directory = tmp_path_factory.mktemp("frames")
    base = make_texture((240, 300), seed=3)
    for k in range(6):
        frame = warp_similarity(base, ZOOM ** k, 0.0,
                                tuple(s * (ZOOM ** k - 1) / (ZOOM - 1) for s in SHIFT))
        Image.fromarray(np.round(frame * 255).astype(np.uint8)).save(directory / f"frame_{10 + k:04d}.png")
    (directory / "notes.txt").write_text("not an image")
    return directory


def test_frame_sequence_indexes_by_number(frames_dir):
    sequence = FrameSequence(frames_dir)
    assert sequence.indices == [10, 11, 12, 13, 14, 15] and len(sequence) == 6
    assert sequence.pairs(first=12) == [(12, 13), (13, 14), (14, 15)]
    assert sequence.load(10).shape == (240, 300) and sequence.load(10).dtype == np.float32
    with pytest.raises(KeyError):
        sequence.load(99)
    with pytest.raises(FileNotFoundError):
        FrameSequence(frames_dir / "missing")


def test_load_gray_scales_by_area_average(frames_dir):
    half = load_gray(frames_dir / "frame_0010.png", scale=0.5)
    full = load_gray(frames_dir / "frame_0010.png")
    assert half.shape == (120, 150)
    np.testing.assert_allclose(half[0, 0], full[:2, :2].mean(), atol=1 / 255)


def test_pipeline_recovers_the_synthetic_motion(frames_dir, tmp_path):
    sequence = FrameSequence(frames_dir)
    seen = []
    tracks = pipeline.track_sequence(sequence, make_tracker("sift-guided"),
                                     progress=lambda *state: seen.append(state))
    assert list(tracks) == sequence.pairs() and seen[-1][:2] == (5, 5)

    motion = pipeline.estimate_motion(tracks, pipeline.image_centre((240, 300)))
    assert len(motion) == 5
    for step in motion:
        assert step.model.zoom == pytest.approx(ZOOM, abs=2e-3)
        assert step.model.rotation == pytest.approx(0.0, abs=2e-3)
        assert step.model.shift == pytest.approx(SHIFT, abs=0.15)
        assert step.inlier_fraction > 0.8

    flight = pipeline.fly(motion, Camera(anchor_frame=15, anchor_altitude_m=50.0), scale=1.0)
    np.testing.assert_allclose(flight.altitude, 50.0 * ZOOM ** np.arange(5, -1, -1), rtol=5e-3)

    pipeline.save_tracks(tmp_path / "tracks.npz", tracks, (240, 300), 1.0)
    restored, shape, scale = pipeline.load_tracks(tmp_path / "tracks.npz")
    assert shape == (240, 300) and scale == 1.0 and list(restored) == list(tracks)
    np.testing.assert_array_equal(restored[(10, 11)][1], tracks[(10, 11)][1])


def test_pairs_with_too_few_tracks_are_skipped():
    tracks = {(1, 2): (np.zeros((2, 2)), np.zeros((2, 2)))}
    assert pipeline.estimate_motion(tracks, np.zeros(2)) == []


def test_cli_run_writes_results(frames_dir, tmp_path, capsys):
    camera = tmp_path / "camera.json"
    camera.write_text(json.dumps({"focal_length_px": 400, "frame_interval_s": 1.0,
                                  "anchor_frame": 15, "anchor_altitude_m": 50.0}))
    out = tmp_path / "out"
    code = main(["run", "--frames", str(frames_dir), "--scale", "1", "--camera", str(camera),
                 "--tracker", "iterative", "--out", str(out)])
    assert code == 0
    for name in ("motion.csv", "trajectory.csv", "summary.json", "motion.png", "flight.png",
                 "trajectory_3d.png", "tracks_iterative.npz"):
        assert (out / name).exists(), name
    summary = json.loads((out / "summary.json").read_text())
    assert summary["end_altitude"] == pytest.approx(50.0)
    assert summary["start_altitude"] == pytest.approx(50.0 * ZOOM ** 5, rel=5e-3)
    assert "reusing" not in capsys.readouterr().out
    assert main(["run", "--frames", str(frames_dir), "--scale", "1", "--camera", str(camera),
                 "--tracker", "iterative", "--out", str(out)]) == 0
    assert "reusing" in capsys.readouterr().out


def test_cli_reports_missing_frames(tmp_path, capsys):
    assert main(["features", "3", "--frames", str(tmp_path / "nowhere")]) == 1
    assert "frame directory not found" in capsys.readouterr().err
