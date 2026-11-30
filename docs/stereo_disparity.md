# Epipolar geometry: the disparity–depth relation

This derivation backs `depth_from_disparity()` in `src/navdet/distance.py`.

## Setup

Two identical pinhole cameras with focal length $f$ (pixels) sit side by side. Their
optical axes are parallel and their centres are a **baseline** $B$ apart along the
x-axis (a *rectified* stereo pair). Put the left camera centre at the origin and the
right one at $(B, 0, 0)$.

A 3-D point $P = (X, Y, Z)$ projects to:

$$
x_L = f\,\frac{X}{Z}, \qquad x_R = f\,\frac{X - B}{Z}, \qquad y_L = y_R = f\,\frac{Y}{Z}
$$

(image coordinates measured from each principal point).

## Epipolar constraint

$P$, the two camera centres $C_L$ and $C_R$, and both image points lie in one plane,
the **epipolar plane**. Its intersection with each image is an **epipolar line**. A
point in the left image can only match a point on its epipolar line in the right image.
This is written $\mathbf{x}_R^\top F\,\mathbf{x}_L = 0$, with $F$ the fundamental matrix.
For a rectified pair, $F$ reduces to

$$
F \propto \begin{bmatrix} 0 & 0 & 0 \\ 0 & 0 & -1 \\ 0 & 1 & 0 \end{bmatrix}
\;\Rightarrow\; y_L = y_R
$$

So epipolar lines are image rows, and the search for a match is 1-D along the same row.

## Disparity → depth

The **disparity** is the horizontal shift of the point between the two images:

$$
d = x_L - x_R = \frac{fX}{Z} - \frac{f(X - B)}{Z} = \frac{fB}{Z}
$$

$$
\boxed{\,Z = \dfrac{f\,B}{d}\,}
$$

The same result follows from similar triangles. The triangle $(P, C_L, C_R)$ with base $B$
at depth $Z$ is similar to the triangle formed by the two image points, whose base is
$B - d$ at depth $Z - f$. So $\frac{B}{Z} = \frac{B - d}{Z - f}$, which also gives $Z = fB/d$.

## Consequences for a robot

* **Depth resolution falls with distance squared.** Differentiating gives
  $\left|\frac{\partial Z}{\partial d}\right| = \frac{fB}{d^2} = \frac{Z^2}{fB}$.
  An error of $\Delta d$ pixels gives a depth error of $\Delta Z \approx \frac{Z^2}{fB}\Delta d$.
* **Worked example.** With $f = 700$ px, $B = 0.12$ m and $Z = 3$ m: $d = 28$ px, and a
  ±0.5 px matching error gives about ±5 cm. At 10 m the disparity is only 8.4 px and the
  same ±0.5 px gives about ±0.6 m. A wider baseline or a longer focal length helps.
* **Comparison with the monocular method used here.** Monocular $Z = f H / h$ needs the
  object's real height $H$ to be known. Stereo needs no object prior, but it costs a second
  camera, calibration and a matching step.
