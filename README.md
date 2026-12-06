# Lunar Descent Odometry

**Recovering a lunar lander's altitude, velocity and 3D trajectory from nothing but its descent-camera images, with every algorithm written from scratch in NumPy.**

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![NumPy only](https://img.shields.io/badge/vision%20stack-NumPy%20only-informational)
![Tests](https://img.shields.io/badge/tests-57%20passing-brightgreen)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![Descent camera view with tracked features, next to the reconstructed altitude](docs/images/descent.gif)

<sub>Imagery: Chang'e-5 landing camera, CNSA / CLEP Ground Research and Application System.</sub>

The input is 144 consecutive frames from the Chang'e-5 landing camera, taken during the last three minutes before touchdown on 1 December 2020. The output is the flight: a descent from about 3.7 km to the surface, including the braking phase, a hover at 100 m, a 9° yaw while the lander chose its landing spot, and the final vertical drop.

No OpenCV, SciPy or learned models are used. Feature selection, Lucas-Kanade optical flow, SIFT, robust model fitting and the trajectory geometry are all implemented here, on top of NumPy arrays.

## Results

| Quantity | Reconstructed value |
|---|---|
| Altitude, first to last frame | 3,674 m → 9.9 m |
| Duration | 168 s (143 frame pairs, 25 of which span two frame intervals) |
| Peak descent speed | 68.5 m/s |
| Horizontal travel | 2,284 m |
| Runtime, full sequence | about 1 minute on a laptop CPU |

![Altitude and velocity against time](docs/images/flight.png)

The altitude curve shows the phases of the landing: a fast approach, braking between frames 360 and 370, a hover at about 100 m, and the slow final descent. Absolute scale comes from a single known altitude (100 m at frame 381); everything else is measured from the images.

## How it works

```mermaid
flowchart LR
    A[Frame k, k+1] --> B[Shi-Tomasi<br/>feature selection]
    A --> C[SIFT matching]
    B --> D[Lucas-Kanade tracking]
    C -- starting guess --> D
    D --> E[Robust similarity fit<br/>zoom, rotation, shift]
    E --> F[Trajectory integration<br/>altitude, position, velocity]
```

1. **Feature selection.** Each frame is scored by the smaller eigenvalue of its structure tensor, computed for every window at once with integral images. The strongest 200 well-spaced points are kept.
2. **Tracking.** Iterative Lucas-Kanade follows each point into the next frame to sub-pixel accuracy. Because Lucas-Kanade only converges from a nearby starting point, each track is seeded with the local median motion of SIFT matches.
3. **Camera motion.** A camera looking straight down at flat ground sees the image change by a similarity transform. Zoom, rotation and shift are fitted to the tracks by trimmed least squares, which discards wrong tracks.
4. **Trajectory.** The zoom between two frames is the ratio of their altitudes, so chaining zooms gives the altitude profile. Image shift, scaled by altitude over focal length, gives horizontal travel. Irregular frame timing is detected from the zoom-rate signal and the time axis is corrected.

The derivations are in [docs/method.md](docs/method.md).

## What the experiments show

### Lucas-Kanade has a hard reach limit

![Flow error against the size of a synthetic shift](docs/images/convergence.png)

On synthetic shifts of known size, a single Lucas-Kanade solve is accurate to 0.015 px up to about 0.7 px of motion and then fails quickly. Iterating extends the reach to about 2.4 px (0.011 px error) and no further: at 3.6 px the error is already 0.68 px.

### Real descent motion is far beyond that limit

![Three trackers on frames 300 to 301](docs/images/pair_300_301.png)

Mean tracked displacement and share of lost tracks, on the same 60 features:

| Frame pair | One-step | Iterative | SIFT-guided |
|---|---|---|---|
| 375 → 376 (hover) | 1.07 px, 2% lost | 1.29 px, 2% lost | 1.29 px, 2% lost |
| 300 → 301 (mid descent) | 0.30 px, 8% lost | 2.38 px, 8% lost | **10.03 px**, 13% lost |
| 409 → 410 (final seconds) | 0.30 px, 10% lost | 2.52 px, 13% lost | **29.85 px**, 58% lost |

During the hover all three trackers agree. Mid-descent the ground moves about 10 px per frame, and only the SIFT-seeded tracker follows it; the other two report small, confident and wrong motions.

### A low fitting error does not mean the answer is right

![Altitude reconstructed from each tracker](docs/images/altitude_comparison.png)

Running the whole pipeline once per tracker, on identical features:

| Tracker | Final altitude | Horizontal travel | Median fit residual |
|---|---|---|---|
| One-step | 99.0 m | 1 m | 0.23 px |
| Iterative | 92.9 m | 9 m | 1.79 px |
| SIFT-guided | 9.9 m | 2,284 m | 0.35 px |

The one-step tracker has the *lowest* residual and the most wrong trajectory: it concludes the lander never left 100 m. Tracks that all barely move agree with each other perfectly. The residual measures self-consistency, not correctness, which is why the trackers were validated against known synthetic motion first.

### The frame timing is irregular, and the pipeline notices

![Zoom, rotation and shift per frame pair](docs/images/motion.png)

Every fifth frame pair shows about twice the zoom and shift of its neighbours. A lander cannot double its speed for one frame and return, and the pattern is too regular to be flight dynamics: those pairs are two frame intervals apart. The pipeline detects 25 such steps by comparing each step's zoom rate with its neighbours' median. Without the correction the flight would last 143 s instead of 168 s and the peak descent speed would be overstated by a factor of two.

The same plot shows the 9° yaw manoeuvre during the hover (frames 370 to 374).

### 3D trajectory

<img src="docs/images/trajectory_3d.png" alt="3D trajectory of the lander" width="560">

## Quick start

```bash
git clone https://github.com/k-yogendra/lunar-descent-odometry.git
cd lunar-descent-odometry
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The tests run on synthetic imagery and need no data. To run the pipeline on the lunar frames, place them in `data/frames/` as described in [data/README.md](data/README.md), then:

```bash
lunar-odometry run --gif        # full reconstruction: CSVs, figures, animation in results/
lunar-odometry compare          # the three trackers over the whole descent
lunar-odometry pair 300 301     # the three trackers on one frame pair
lunar-odometry convergence      # flow error against synthetic shift size
lunar-odometry features 276     # selected features and the score map
```

`scripts/reproduce.sh` regenerates every figure and number in this README.

The pipeline is not specific to this mission. Any sequence of numbered images from a downward-looking camera works; pass `--camera ''` for a reconstruction in relative units when no focal length or altitude reference is available.

### As a library

```python
from lunar_odometry import (Camera, FrameSequence, estimate_motion, make_tracker,
                            track_sequence)
from lunar_odometry.pipeline import fly, image_centre

frames = FrameSequence("data/frames", scale=0.25)
tracks = track_sequence(frames, make_tracker("sift-guided"))
motion = estimate_motion(tracks, image_centre(frames.load(270).shape))
flight = fly(motion, Camera.from_json("configs/change5_lcam.json"), scale=0.25)

print(flight.summary())          # altitude range, duration, peak speed, ...
flight.save_csv("trajectory.csv")
```

## Project layout

```
src/lunar_odometry/
    gradients.py      image derivatives
    features.py       Shi-Tomasi feature selection (integral-image, closed-form eigenvalues)
    lucas_kanade.py   one-step and iterative Lucas-Kanade
    sift.py           SIFT detector, descriptor and matcher, batched per pyramid level
    trackers.py       the three trackers behind one interface; SIFT-seeded tracking
    similarity.py     closed-form and robust similarity fitting
    trajectory.py     altitude, frame-timing correction, ground track, velocity
    pipeline.py       frames -> tracks -> motion -> flight
    experiments.py    convergence sweep and per-pair tracker comparison
    viz.py, cli.py    figures and the command-line interface
tests/                57 tests on synthetic imagery with known ground truth
configs/              camera constants
docs/                 method notes and figures
```

## Engineering notes

- **Vectorised SIFT.** Orientations and descriptors are computed for all keypoints of a pyramid level in one batch, from a scale- and rotation-normalised grid of bilinear samples. Extraction takes about 0.1 s per 588 × 432 frame, with no per-keypoint Python loop.
- **Fast feature scoring.** The structure tensor of every window comes from three integral images, and the smaller eigenvalue from its closed form, instead of an eigen-decomposition per pixel.
- **Closed-form similarity fit.** Writing points as complex numbers turns the similarity into a complex line fit, solved in three lines without a linear solver. A test checks it against generic least squares.
- **Tested against ground truth.** The trajectory code is verified on a simulated descent with known camera path, the trackers on images shifted by known amounts, and SIFT on images warped by a known zoom and rotation.

## Limitations

- **Scale drift.** Altitude is a product of per-frame zooms anchored at one frame. Errors compound with distance from the anchor, so the starting altitude (111 steps away) is the least certain number in the results table.
- **Flat ground, nadir camera.** The first few frames are taken while the lander is still finishing its pitch-over. The model reads the camera's rotation as horizontal travel there, producing an implausible velocity spike in the first seconds.
- **Strong zoom near touchdown.** In the last frames the image zooms by 10 to 18% per frame. A window no longer moves as a rigid patch, and more than half the tracks are lost. An affine or pyramidal tracker would be the natural next step.
- **Frame-timing correction** relies on the descent rate changing slowly, and is switched off while hovering.

## Data and references

- Chang'e-5 Landing Camera (LCAM) level 2A images, 1 December 2020. Ground Research and Application System of China's Lunar and Planetary Exploration Program, <https://moon.bao.ac.cn>.
- Altitude reference (about 100 m at frame 381): the radio-tracking reconstruction of the Chang'e-5 descent published in *Remote Sensing* 13, 4837 (2021).
- B. D. Lucas and T. Kanade, "An Iterative Image Registration Technique with an Application to Stereo Vision", IJCAI 1981.
- J. Shi and C. Tomasi, "Good Features to Track", CVPR 1994.
- D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", IJCV 2004.

## License

Code is released under the [MIT License](LICENSE). The lunar imagery shown in the figures belongs to its original publisher and is not covered by that license.
