#!/usr/bin/env bash
# Regenerate every number and figure quoted in the README.
# Needs the frames in data/frames (see data/README.md). Takes about three minutes.
set -euo pipefail
cd "$(dirname "$0")/.."

lunar-odometry compare                 # all three trackers over the whole descent
lunar-odometry run --gif               # full reconstruction with the SIFT-guided tracker
lunar-odometry features 276
lunar-odometry convergence
lunar-odometry pair 375 376            # hover: small motion
lunar-odometry pair 300 301            # mid descent: ~10 px per frame
lunar-odometry pair 409 410            # final seconds: ~30 px per frame, 15 % zoom

mkdir -p docs/images
cp results/descent.gif results/features_276.png results/convergence.png \
   results/pair_300_301.png results/pair_409_410.png results/motion.png results/flight.png \
   results/trajectory_3d.png results/altitude_comparison.png docs/images/
echo "figures copied to docs/images/"
