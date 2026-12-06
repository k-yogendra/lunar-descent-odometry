# Method

Notation: images are indexed `I(x, y)` with `x` to the right and `y` down.
`f` is the focal length in pixels and `Z` the altitude.

## 1. Optical flow

If a surface point keeps its brightness while it moves by `(u, v)` between two
frames, a first-order expansion gives one equation per pixel:

$$I_x u + I_y v + I_t = 0$$

One equation cannot determine two unknowns: a single pixel only reveals motion
along its gradient (the aperture problem). Lucas-Kanade assumes all pixels of
a small window share the same motion and solves the stacked equations
$A\,[u\ v]^T = b$ in the least-squares sense, with one row $[I_x\ I_y]$ of $A$
per pixel and $b = -I_t$:

$$\begin{bmatrix}u\\ v\end{bmatrix} = G^{-1}A^Tb,\qquad
G = A^TA = \begin{bmatrix}\sum I_x^2 & \sum I_xI_y\\ \sum I_xI_y & \sum I_y^2\end{bmatrix}$$

`G` is the structure tensor of the window. The solve is stable only when both
of its eigenvalues are large, which is exactly the Shi-Tomasi criterion used to
choose the points in the first place: on a flat patch both eigenvalues are
near zero, on an edge one is, and only a corner or rough texture has two
large ones.

**Iteration.** The linearisation holds for about a pixel of motion. The
iterative tracker keeps the template window from the first image fixed,
samples the second image at the current estimate, solves for the residual
motion and repeats until the update is below 0.001 px. This extends the
reach to two or three pixels.

**Seeding.** Mid-descent the ground moves 10 px per frame and near touchdown
30 px. SIFT matches are indifferent to the size of the motion, so each point
starts from the median displacement of its eight nearest SIFT matches.
Lucas-Kanade then only has to refine. Each point is also tracked from zero,
and the zero-start result is kept if its window matches the template better,
which guards against misleading matches.

## 2. Camera motion between two frames

Take a world frame fixed to the first image: `X` to its right, `Y` toward its
top, `Z` up. With the camera at `C`, altitude `Z` and heading `ψ`, looking
straight down at flat ground, a ground point `G` appears at

$$\mathbf{x} = \frac{f}{Z}\,D\,R(-\psi)\,(G - C),\qquad D = \mathrm{diag}(1, -1)$$

measured from the image centre (`D` flips `y`, which points down in the
image). Eliminating `G` between two consecutive frames gives a similarity:

$$\mathbf{x}_{k+1} = s_k\,R(\theta_k)\,\mathbf{x}_k + \mathbf{t}_k$$

$$s_k = \frac{Z_k}{Z_{k+1}},\qquad \theta_k = \psi_{k+1} - \psi_k,\qquad
\mathbf{t}_k = -\frac{f}{Z_{k+1}}\,D\,R(-\psi_{k+1})\,(C_{k+1} - C_k)$$

**Fitting.** Writing points as complex numbers `z = x + iy` turns the model
into a line, `z' = a z + t` with `a = s e^{iθ}`, whose least-squares solution
is the usual regression formula:

$$a = \frac{\sum \overline{(z_j - \bar z)}\,(z'_j - \bar z')}{\sum |z_j - \bar z|^2},\qquad t = \bar z' - a\,\bar z$$

Wrong tracks are removed by trimmed least squares: fit, keep the tracks whose
residual is below three times the median residual of the current inliers (at
least 1 px), refit, for four rounds.

## 3. Trajectory

**Altitude.** $Z_{k+1} = Z_k / s_k$ gives every altitude relative to the
first. One known altitude fixes the scale of the whole flight.

**Ground track.** Inverting the expression for the shift:

$$C_{k+1} - C_k = -\frac{Z_{k+1}}{f}\,R(\psi_{k+1})\,D\,\mathbf{t}_k$$

**Time.** The log zoom of a step is proportional to its duration when the
descent rate changes slowly. A step whose log zoom is about twice the median
of its neighbours spans two frame intervals. Steps are assigned
`round(rate / local median)` intervals, except where the median is below
0.5 % per frame (hover), where the ratio carries no information.

**Velocity** is the difference of consecutive positions over the corrected
time step, and **time to contact** is $Z / (-v_Z)$.

## 4. Error sources

- A relative error `ε` in one zoom is a relative error `ε` in every altitude
  on the far side of it from the anchor frame; errors accumulate as a random
  walk in log altitude.
- An error in the anchor altitude scales all lengths and speeds by the same
  factor and leaves the shape of the path, the timing and the time to
  contact unchanged.
- An error in the focal length leaves altitudes unchanged and scales
  horizontal distances inversely.
- Camera tilt is not modelled; it appears as spurious horizontal velocity.
