# PineSim HarvestField — from Standby to the Crate with a Diffusion Policy and a Residual SAC

||ヽ(\*￣▽￣\*)ノミ|Ю

**Version 7 of the pineapple-harvest simulation. A wrist camera finds the fruit, the grip point T2 is chosen on the
part of the fruit shoulder the camera really saw, the entry point T1 is placed 20 cm outside it in the widest gap
between the leaves, a path-diffusion model draws a curved path to T1, and the gripper goes straight in with the tool
axis pivoting about T1 (remote centre of motion). A residual Soft Actor-Critic policy adds a small learned correction.
Everything runs in MuJoCo with a UR10e arm, a U-jaw gripper and an ATEX XGH505H tracked carrier.**

![python](https://img.shields.io/badge/python-3.10%2B-blue) ![mujoco](https://img.shields.io/badge/MuJoCo-3.x-orange)
![sb3](https://img.shields.io/badge/Stable--Baselines3-SAC-green) ![torch](https://img.shields.io/badge/PyTorch-diffusion%20%2B%20U--Net-red)
![viewer](https://img.shields.io/badge/viewer-Drake%20Meshcat%20HTML-purple)

![The terms used in this README, drawn on the v7 scene](assets/images/terms_scene.jpg)

---

## Abstract

One harvest cycle starts with the arm folded in its standby pose on the carrier and ends when the fruit lies in a
crate and the arm is back in standby. Nothing in the motion pipeline reads the fruit or the leaves from the simulator:
the robot decides only from its wrist RGB-D camera. Version 7 replaces the fixed decision of version 6
([Pineapple-Harvest-Festival](https://github.com/Nagisa-ws/Pineapple-Harvest-Festival)) with an explicit chain:

1. a **U-Net** labels the camera pixels (background, leaf, fruit, crown) — pretraining 1;
2. the gripper is **aimed** so that its nose line passes through the visible shoulder, and the camera looks again;
3. **T2** is chosen on an 8 × 8 grid over the shoulder, using only the cells the camera saw;
4. **T1** lies 0.20 m outside T2 along the direction with the widest leaf clearance; the whole gripper body on the
   line T1 → T2 must clear the neighbour fruits;
5. a **path-diffusion policy** draws the curve from the jaw tips to T1, judged as the tube that the gripper body sweeps
   through the leaves — pretraining 2;
6. the insertion T1 → T2 is straight under a **remote-centre-of-motion (RCM)** constraint: the tool axis always passes
   through T1;
7. a **residual SAC** policy corrects the motion on the way to T1 and on the line, and votes on the insertion depth;
8. grip, **pluck** (with tilt, twist and pull as backups), exit through T1 and transport to the crate are scripted
   and guarded.

On the author's own machine (realistic field, 2 × 30 plants, pluck harvest, SAC on) the robot placed
**49 of 60 fruits (81.7 %)** in the crates. Measured from the first look at a fruit until it lay in the crate, a fruit
took **25.6 s** on average (motion + computing, all 49 under 40 s); counting the repeated attempts the mean cycle was
**29.8 s**. On the development machine the same chain reached 55 / 60 with SAC and 54 / 60 without it, and 24 / 24
against 21 / 24 when leaf gusts and vehicle shake were switched on. As in version 6, the honest reading is that the
learned correction has **not yet been shown to be better** than the reference controller alone; the performance comes
from perception, the decision geometry, the path model and the guarded scripted harvest
([Results](#7-results)).

---

## Table of contents

1. [What changed from version 6](#1-what-changed-from-version-6)
2. [System overview](#2-system-overview)
3. [Notation](#3-notation)
4. [One harvest, step by step: from standby to the crate](#4-one-harvest-step-by-step-from-standby-to-the-crate)
5. [The Diffusion Policy (pretraining 2)](#5-the-diffusion-policy-pretraining-2)
6. [The residual SAC policy](#6-the-residual-sac-policy)
7. [Results](#7-results)
8. [Main parameters](#8-main-parameters)
9. [Project structure](#9-project-structure)
10. [Installation and usage](#10-installation-and-usage)
11. [Towards a real robot](#11-towards-a-real-robot)
12. [Limitations](#12-limitations)
13. [Acknowledgements and license](#13-acknowledgements-and-license)

---

## 1. What changed from version 6

| Step | Version 6 | Version 7 (this repository) |
|---|---|---|
| Look | Survey + close view, HSV colour thresholds | One survey view; a trained U-Net labels fruit, crown and leaf |
| Aim the gripper | — | Nose line through the pseudo T2 (centre of the visible shoulder), second view |
| Choose T2 | Diffusion vote over an 8 × 8 **image** window | 8 × 8 grid on the fruit **surface**, only cells the camera saw |
| Choose T1 | 20 cm out, 6 directions −10° … 40° | 20 cm out, 3 directions 10° / 20° / 35° (50° as fallback); gripper body must clear the neighbour fruits |
| Move to T1 | Planned route | **Path diffusion** + tube objective, re-drawn on the way (receding horizon) |
| T1 → T2 | Straight line, residual fades out near T2 | Straight line under **RCM** about T1; fast, slow over the last 7 cm; SAC depth vote |
| Pick | Twist up to 125°, then pull | **Pluck** about the line stalk-top → T1; backups: tilting pluck, twist, pull |
| Speed | Slower near every fruit | Joint speed limit everywhere except the last straight piece, the grip and the pick |

---

## 2. System overview

![The eleven steps of one harvest](assets/images/pipeline.png)

| Part | Model in the simulation |
|---|---|
| Arm | UR10e (6 DoF), mounted 0.911 m high on the carrier bed, joint speed limits 2.09 / 2.09 / 3.14 / 3.14 / 3.14 / 3.14 rad/s |
| Gripper | U-jaw parallel gripper on a slider; closed jaws 18.8 cm wide and 6.0 cm thick |
| Camera | RGB-D on the wrist, 640 × 480, vertical field of view 58°, 12 cm beside the jaws, optical axis parallel to the tool axis |
| Vehicle | ATEX XGH505H tracked carrier with two crates (35.5 × 47.7 cm, 8 places each) |
| Field (evaluation) | Raised bed, 2 rows × 30 mesh pineapples, 0.30 m apart, one articulated mesh per leaf around the target |
| Field (training) | Light scene `xgh_light`: primitive shapes and procedural plants, 2 × 2 plants |
| Control | Physics step 1 ms, control step 20 ms (50 Hz) |

The robot never uses simulator ground truth while it works. Ground truth is used only to build the scenes, to make
the training labels of the two pretrained models, and to report errors.

![The harvest cycle in the realistic field](assets/images/cycle_overview.jpg)

---

## 3. Notation

| Symbol | Meaning |
|---|---|
| $`T_2`$ | grip point on the fruit shoulder (where the pad centre goes) |
| $`T_1`$ | entry point, 0.20 m outside $`T_2`$; RCM pivot |
| $`\hat d`$ | unit outward direction of the insertion line, $`T_1 = T_2 + 0.20\,\hat d`$ |
| $`P_{\text{pre}}`$ | pre-grasp point, 0.07 m outside $`T_2`$ on the same line |
| $`p_{\text{tip}}`$, $`R`$ | jaw-tip position and tool rotation; tool $`z`$ = approach direction |
| $`c,\ \hat u,\ r,\ h`$ | estimated fruit centre, axis, radius, half height |
| $`\{\ell_i\}`$ | leaf points from the camera (voxel 2 cm), radius $`\rho_i`$ |
| $`a \in [-1,1]^6`$ | normalised Cartesian action: 3 translations, 3 rotations |
| $`\Delta p_{\max} = 0.05`$ m, $`\Delta\theta_{\max} = 0.08`$ rad | step size of the action per 20 ms |
| $`k_s = 10\ \text{s}^{-1}`$ | servo rate, so $`\lVert a_p\rVert = 1`$ asks for $`\Delta p_{\max} k_s = 0.5`$ m/s |

All angles of directions ("elevation") are measured from the plane across the fruit axis.

---

## 4. One harvest, step by step: from standby to the crate

The pictures are frames of short step clips rendered from the v7 scene; the coloured marks were drawn on them. Most clips were slowed down, so the pictures show the method, not the timing.

### Step 0 — Drive to the next fruit

The carrier drives along the row until the next remembered fruit is $`\Delta x^\ast = 1.05`$ m ahead of the arm base
(accepted window 0.78–1.12 m). The drive is a proportional controller on the track speed, independent of the arm:

```math
v = \operatorname{sign}(e)\,\max\!\big(\lvert \operatorname{clip}(k_x e,\,-v_{\max},\,v_{\max})\rvert,\ v_{\min}\big),\qquad
e = x^\ast - x,\quad k_x = 2.5\ \text{s}^{-1},\ v_{\max} = 0.45\ \text{m/s},\ v_{\min} = 0.05\ \text{m/s},
```

and $`v = 0`$ once $`\lvert e\rvert < 1.5`$ cm; then the brakes hold the wheels while the arm works. Heading and sideways
drift are corrected through the left/right track speed difference.

### Step 1 — Standby

![Step 1: standby](assets/images/step_01_standby.jpg)

The arm waits folded above the canopy, pointing forward, beside the crates. Every fruit is one session: the arm starts
and ends it in this posture. A session that fails skips the fruit; a missed grasp gets one more attempt from standby.

All scripted joint moves (survey, look, return) use trapezoidal joint profiles at the joint speed limit:
$`\dot q_{\max} = 2.0`$ rad/s for the base and shoulder (1.5 × for elbow and wrists) and $`\ddot q_{\max} = 7.5`$ rad/s².

### Step 2 — Look

![Step 2: look](assets/images/step_02_look.jpg)

**Survey.** The camera is moved to views on a circle of radius 0.45 m, 0.35 m above the base, looking 62° down, at
azimuths 0°, −50°, +50°. The survey stops at the first view that shows the required fruit.

**Camera model.** A pixel $`(u, v)`$ with depth $`z`$ is back-projected with the calibrated camera pose
$`(R_c, t_c)`$:

```math
X = R_c \begin{bmatrix} (u - c_x)\,z/f_x \\ (v - c_y)\,z/f_y \\ z \end{bmatrix} + t_c,\qquad
f_y = \frac{H/2}{\tan(\mathrm{fov}_y/2)} = \frac{240}{\tan 29^\circ} \approx 433\ \text{px}.
```

Simulated noise: RGB noise σ = 5, brightness × 0.8–1.2, depth noise $`\sigma_z = 0.006\,z + 0.002`$ m, 1 % invalid
depth, calibration error 0.3° / 3 mm.

**Pixel classes (pretraining 1).** A small U-Net (118,964 parameters, input 320 × 240) gives class scores
$`s_k(u, v)`$ for $`k \in`$ {background, leaf, fruit, crown}; the label is $`\arg\max_k s_k`$. It is trained with a
class-weighted cross-entropy, the weight of a class being $`w_k = \operatorname{clip}\big(1/\sqrt{\pi_k/\max_j \pi_j},\,1,\,4\big)`$
for the pixel share $`\pi_k`$:

```math
\mathcal{L}_{\text{seg}} = -\frac{1}{N}\sum_{n} w_{y_n} \log \frac{e^{s_{y_n}(n)}}{\sum_k e^{s_k(n)}}.
```

![The wrist image and the classes predicted by the model](assets/images/vision_segmentation.jpg)

The committed model (`models/seg_unet.pt`) reached a pixel accuracy of 92.7 % on 200 validation images of another field (colour thresholds: 87.6 %);
IoU background 0.88, leaf 0.91, fruit 0.67, crown 0.65 (`outputs/pretrain/seg/metrics.json`,
examples in `outputs/pretrain/seg/examples.png`).

**Fruit model.** Fruit pixels are back-projected, voxelised (1.2 cm) and clustered (single link, 3.5 cm, ≥ 25
points). Each cluster is fitted with a cylinder whose axis $`\hat u = (t_x, t_y, 1)/\lVert\cdot\rVert`$ may tilt at most
18°, by robust least squares on the middle 80 % of the visible height:

```math
\min_{c_x, c_y, t_x, t_y, r}\ \sum_j \operatorname{soft\_l1}\Big(\big\lVert (X_j - c_0) - ((X_j - c_0)\cdot\hat u)\,\hat u\big\rVert - r\Big)
+ w\,(t_x^2 + t_y^2),\qquad r \in [0.060, 0.076]\ \text{m},
```

with a small prior $`w`$ that keeps the axis vertical when the visible arc is short. The height follows from the
visible top (the bottom is usually hidden): $`H = \operatorname{clip}\big(\max(h_{97} - h_{3},\ 1.3 \cdot 2r),\ 0.14,\ 0.22\big)`$.
The nearest plausible fruit (centre 0.48–0.84 m above the ground) is harvested first.

### Step 3 — Aim the gripper

![Step 3: aim](assets/images/step_03_aim.jpg)

The **pseudo T2** $`\tilde T_2`$ is the visible shoulder point whose pixel is nearest to the centre of the shoulder
window (fruit pixels between the fruit centre and the crown base). The gripper is moved so that its **nose line**
(tool $`z`$ through the closed jaw tips) passes through $`\tilde T_2`$. For a nose direction coming from the
horizontal unit vector $`\hat a`$ (fruit → robot), turned by $`\psi`$ about the vertical and looking down by
$`\varepsilon`$:

```math
\hat n = -\big(\cos\varepsilon\; R_z(\psi)\,\hat a + \sin\varepsilon\; \hat e_z\big),\qquad
p_{\text{tip}} = \tilde T_2 - D\,\hat n,\quad D = \operatorname{clip}\big(\max(D_{\text{now}},\,0.55),\ \cdot,\ 0.85\big)\ \text{m}.
```

Directions $`(\varepsilon, \psi)`$ are tried in the order (42°, 0°), (30°, 25°), (30°, −25°), (50°, 0°), (30°, 45°).
The jaw tips never move closer to the fruit while aiming. In the aligned view the residual offset of the refined
pseudo T2 from the nose line,

```math
\delta = (\tilde T_2 - p_{\text{tip}}) - \big((\tilde T_2 - p_{\text{tip}})\cdot\hat n\big)\,\hat n,
```

is corrected sideways (at most twice) when $`\lVert\delta\rVert > 2`$ cm. The gripper is rolled a quarter turn for this
view, so that the camera sits beside the jaws and sees more of the shoulder.

### Step 4 — Choose T2 (grip point)

![Step 4: choose T2](assets/images/step_04_choose_t2.jpg)

The shoulder is the half cylinder facing the camera, from 50 % to 92.5 % of the fruit height and ±60° around the
axis, divided into 8 height rows × 8 columns. With $`\hat e_0`$ the unit vector across the axis toward the camera and
$`\hat e_1 = \hat u \times \hat e_0`$, the centre of cell $`(j, i)`$ is

```math
f_j = 0.50 + \frac{j + 0.5}{8}\,(0.925 - 0.50),\qquad \varphi_i = -60^\circ + \frac{i + 0.5}{8}\,120^\circ,
```

```math
T_2^{(j,i)} = c + (2f_j - 1)\,h\,\hat u + r(h_j)\,\big(\cos\varphi_i\,\hat e_0 + \sin\varphi_i\,\hat e_1\big),\qquad
r(h_j) = r\sqrt{\max\!\Big(1 - \big(\tfrac{(2f_j - 1)h}{1.1\,h}\big)^2,\ 0.25\Big)} .
```

A cell is a candidate only if **the camera saw at least 2 points of the fruit surface in it** (a cell covered by a leaf
has none). This is the main difference from version 6: T2 can no longer be placed on a part of the fruit that is hidden.

![Geometry of T2 and T1](assets/images/geometry_t2_t1.png)

### Step 5 — Choose T1 (entry point)

![Step 5: choose T1](assets/images/step_05_choose_t1.jpg)

For every candidate cell and elevation $`e \in \{10^\circ, 20^\circ, 35^\circ\}`$ (50° only when every standard
direction would touch a neighbour fruit), with $`\hat r = \cos\varphi\,\hat e_0 + \sin\varphi\,\hat e_1`$:

```math
\hat d = \frac{\cos e\;\hat r + \sin e\;\hat u}{\lVert\cdot\rVert},\qquad T_1 = T_2 + 0.20\,\hat d,\qquad P_{\text{pre}} = T_2 + 0.07\,\hat d .
```

High cells are entered steeply: below $`e_{\min}(f) = \operatorname{interp}(f;\ [0.60, 0.72, 0.85] \to [10^\circ, 20^\circ, 35^\circ])`$
a direction is skipped, so that a grip just under the crown does not slip.

**Score (computed from the camera, not learned).** With the leaf points $`\ell_k`$ (radius $`\rho_k`$) and the segment
$`\overline{T_1 T_2}`$:

```math
C_{\text{line}} = \min\!\Big(\min_k\big[\operatorname{dist}(\ell_k, \overline{T_1T_2}) - \rho_k\big],\ 0.15\Big),\qquad
C_{\text{pt}} = \min\!\Big(\min_k\big[\lVert \ell_k - T_2\rVert - \rho_k\big],\ 0.15\Big),
```

```math
S = C_{\text{line}} + 0.5\,C_{\text{pt}} - 0.02\,\frac{f - 0.50}{0.425} - 0.02\,\frac{\lvert\varphi\rvert}{60^\circ}.
```

A candidate is dropped when the line passes within 3 cm of another fruit, or when the **gripper body** pushed in along
the line does not clear every other fruit by 1 cm. The body is the box $`[-0.20, L] \times [-w/2, w/2] \times [-t/2, t/2]`$
in the line frame $`(\hat s, \hat x, \hat y)`$ with $`w = 0.188`$ m, $`t = 0.060`$ m; for a fruit (sphere centre $`o`$,
radius $`\rho_o`$) with coordinates $`(s, a, b)`$ in that frame,

```math
d_{\text{body}} = \sqrt{\big(s - \operatorname{clip}(s, -0.20, L)\big)^2 + \max(\lvert a\rvert - \tfrac{w}{2}, 0)^2 + \max(\lvert b\rvert - \tfrac{t}{2}, 0)^2}\; - \rho_o \;\ge\; 0.01\ \text{m}.
```

The best 4 candidates that are not next to each other (≥ 3.5 cm apart or ≥ 12° different) go to the path generator.

### Step 6 — Move to T1 (Diffusion Policy + SAC)

![Step 6: move to T1](assets/images/step_06_move_to_t1.jpg)

**Base curve.** A cubic Bézier curve from the jaw tips $`P_0`$ (leaving along the nose line $`\hat d_0`$) to $`T_1`$,
arriving along the insertion line $`\hat d_1 = -\hat d`$ (chord length $`L`$):

```math
B(s) = (1-s)^3 P_0 + 3(1-s)^2 s\,(P_0 + 0.4L\,\hat d_0) + 3(1-s)s^2\,(T_1 - 0.35L\,\hat d_1) + s^3\,T_1,\qquad s \in [0, 1].
```

**Path = base curve + 16 numbers.** Eight intermediate points at $`s_k = k/9`$ are shifted across the curve:

```math
M_k = B(s_k) + w_k\,\big(o_{k,1}\,\hat e_1(s_k) + o_{k,2}\,\hat e_2(s_k)\big),\qquad o_{k,\cdot} = 0.04\,x_{k,\cdot}\ \text{m},\quad \lvert o\rvert \le 0.10\ \text{m},
```

where $`\hat e_1`$ is horizontal and $`\hat e_2 = \hat t \times \hat e_1`$, and the weight
$`w_k = \operatorname{sm}(s_k/0.35)\cdot\operatorname{sm}\big((1 - s_k)/0.25\big)`$ with $`\operatorname{sm}(x) = 3x^2 - 2x^3`$ (clipped to
[0, 1]) fades the offsets in after the start and out before T1, so the path still arrives straight along the line.
The points are joined by a smooth spline. The 16 numbers $`x \in \mathbb{R}^{16}`$ are what the Diffusion Policy
generates ([section 5](#5-the-diffusion-policy-pretraining-2)): 16 samples per T1 candidate, 10 DDIM steps each.

![A real example of the path parameterisation](assets/images/dp_path_shape.png)

**Tube objective.** Each proposal is judged as the space swept by the closed gripper body: an elliptic cross-section
with half axes $`a = 0.106`$ m and $`b = 0.042`$ m (gripper + 1.2 cm margin), 0.20 m long behind the tips. For a leaf
point with coordinates $`(u, v, w)`$ in the tool frame of a path sample, the intrusion depth is the shortest way out:

```math
\delta = \begin{cases}\max\!\Big(0,\ \min\big(a'\sqrt{1 - (v/b')^2} - \lvert u\rvert,\ \ b'\sqrt{1 - (u/a')^2} - \lvert v\rvert\big)\Big) & \text{if } (u/a')^2 + (v/b')^2 < 1,\ -0.20 \le w \le \rho \\ 0 & \text{otherwise}\end{cases}
```

with $`a' = a + \rho`$, $`b' = b + \rho`$; $`\delta_i`$ is the largest depth over all samples of the path. Leaves near their
plant base are stiffer, so they weigh more:

```math
\begin{aligned}
J &= \sum_i \lambda_i\,\delta_i + 0.05\,\beta_{\max} + 0.02\,\max(\ell - L, 0) + 0.02\,\max\!\Big(\frac{0.05}{R_{\min}} - 0.5,\ 0\Big),\\
\lambda_i &= \operatorname{clip}\!\Big(\frac{0.30}{d_{\text{base},i}},\ 1,\ 3\Big),\qquad \beta_{\max} = \max_i \frac{\delta_i}{\max(d_{\text{base},i},\ 0.05)} .
\end{aligned}
```

A path is rejected when the predicted root bend $`\beta_{\max} > 17^\circ`$, when more than 10 % of it runs through space the
camera did not see free, or when the jaw-tip bend radius $`R_{\min} < 5`$ cm. The best paths (at most 6) are then rolled
out through inverse kinematics and checked for contacts with the robot itself, the carrier, the crates, the fruits and
stalks.

![The tube objective](assets/images/tube_objective.png)

**Receding horizon.** On the way to T1 the rest of the path is drawn again from the newest camera image (set to
12.5 Hz, 6 samples). A new path replaces the old one only if it is clearly better, and only after its real computing
time has passed:

```math
J_{\text{new}} < J_{\text{old}} - \max(0.15\,\lvert J_{\text{old}}\rvert,\ 0.01),\qquad \text{and not within 0.12 m of } T_1 .
```

**Reference controller (pure pursuit).** With $`g`$ the waypoint $`L_{\text{la}}`$ metres ahead of the nearest waypoint
($`L_{\text{la}} = 0.12`$ m on the approach, 0.10 m on the line):

```math
a_p^{\text{ref}} = s_\phi\,\operatorname{sat}\!\Big(\frac{k_p\,(g - p_{\text{tip}})}{\Delta p_{\max}}\Big)\cdot\operatorname{clip}\!\Big(1 - \frac{\theta_{\text{lag}} - 3^\circ}{8^\circ},\ 0.1,\ 1\Big),\qquad
a_\theta^{\text{ref}} = \operatorname{sat}\!\Big(\frac{0.8\,\operatorname{Log}(R_{\text{des}} R^\top)}{\Delta\theta_{\max}}\Big),
```

with $`\operatorname{sat}(v) = v/\max(1, \lVert v\rVert)`$, phase gain $`k_p = 4`$ (1.5 while retreating and lifting) and
$`\theta_{\text{lag}}`$ the angle between the actual and the desired tool orientation (the lag factor is active near T1
and on the line, so that the hand never runs ahead of its own turn).

**Executed action and joint speed limit.** The SAC correction is added (section 6), the Cartesian step is turned into
joint targets by damped least-squares IK, and the joint step is scaled uniformly so that no joint exceeds its limit:

```math
\Delta q = J^\top\big(JJ^\top + \lambda^2 I\big)^{-1} e,\qquad \lambda \in [10^{-4},\ 5\cdot10^{-2}],\qquad
\Delta q \leftarrow \frac{\Delta q}{\max\!\big(1,\ \max_j \lvert\Delta q_j\rvert / (\dot q_{\max,j}/k_s)\big)} .
```

### Step 7 — Straight in, T1 → T2, with T1 as the pivot

![Step 7: insertion](assets/images/step_07_insertion.jpg)

From the moment the jaw tips are at T1 (within 1.2 cm and 4°, or after 25 control steps within 3 cm), T1 becomes a
**remote centre of motion**. The tool axis is aimed from T1 at the jaw tips every step:

```math
\hat z = \frac{p_{\text{tip}} - T_1}{\lVert p_{\text{tip}} - T_1\rVert},\qquad \hat x = \frac{\hat e_z \times \hat z}{\lVert\cdot\rVert},\qquad
R_{\text{RCM}} = \big[\hat x,\ \hat z \times \hat x,\ \hat z\big],
```

so when the leaves push the hand aside, the gripper swings about T1 instead of sliding sideways through the entry. The
pivot error recorded for every fruit is

```math
e_{\text{RCM}} = \big\lVert (T_1 - p_{\text{tip}}) - \big((T_1 - p_{\text{tip}})\cdot\hat z\big)\hat z \big\rVert .
```

The insertion runs at the joint speed limit to the pre-grasp point and at **0.10 m/s** over the last 7 cm. In the committed
60-plant evaluation the mean pivot error on the line was 4.7 mm (maximum 16.6 mm).

![RCM insertion and the pluck](assets/images/rcm_pluck.png)

**Depth vote.** On the last 7 cm the SAC policy does not move the arm; the mean of what it asked for along the tool axis
moves the insertion depth of the open jaws by at most ±1 cm:

```math
\Delta_{\text{depth}} = 0.010\ \text{m}\cdot\operatorname{clip}\!\Big(\frac{1}{N}\sum_{t} a^{\text{SAC}}_{p,t}\cdot\hat z_t,\ -1,\ 1\Big).
```

### Step 8 — Grip

![Step 8: grip](assets/images/step_08_grip.jpg)

| Sub-step | What happens | Guard |
|---|---|---|
| Hold at T2 | Pose held until < 4 mm and < 1.5° (≤ 40 steps) | — |
| Open | Jaws open (0.3 s) | — |
| Advance | 2.5 mm per step until the fruit axis is between the pads, plus the depth vote | one jaw > 12 N → back off 12 mm, shift 8 mm toward that jaw (≤ 3 times) |
| Close | 0.6 s; both pads must feel ≥ 2 N | otherwise `grasp_miss` |
| Re-grip by touch | If the widest section is > 1 cm off the pad centre line: open 12 mm, shift, close (≤ 2 times) | shift ≤ 3 cm |

The pads aim 1.5 cm below the estimated fruit centre (the estimate lies 0–2 cm high because the bottom is hidden).
The fine moves use an integral term against the soft joint servos and keep the RCM: the grip point $`G`$ goes where the
move wants it and the tool turns so that its axis passes through T1,

```math
b_{t+1} = \operatorname{clip}_{\lVert\cdot\rVert \le 0.04}\big(b_t + 0.12\,(p^\ast - p_t)\big),\qquad p_{\text{cmd}} = p^\ast + b_{t+1},\qquad
\hat z = \frac{G - T_1}{\lVert G - T_1\rVert}\ \ \text{when}\ \lVert G - T_1\rVert > 0.08\ \text{m}.
```

### Step 9 — Pick

![Step 9: pick](assets/images/step_09_pick.jpg)

**Stem model.** The fruit sits on a stem link with torsion, bending and tension springs. Every plant draws its own
break values; the stem snaps when one of the three is exceeded:

```math
F_{\text{pull}} > F_{\text{b}} \in [60, 120]\ \text{N},\qquad \tau_{\text{twist}} = k_t\,\varphi > \tau_{\text{b}} \in [0.8, 2.0]\ \text{N m}\ (k_t = 1.0\ \text{N m/rad}),\qquad
\beta_{\text{stem}} > \beta_{\text{b}} \in [35^\circ, 50^\circ].
```

**Pluck (the method of version 7).** The base of the fruit (top of the stalk) is
$`b = G + \hat u\,\big((c - G)\cdot\hat u - h\big)`$. The gripped fruit is turned about the line from $`b`$ to $`T_1`$,
$`\hat w = (T_1 - b)/\lVert T_1 - b\rVert`$, while it is lifted slightly along its own axis. A point $`x`$ of the hand
moves by Rodrigues' rotation:

```math
x(\theta) = b + \lambda(\theta)\,\hat u + \mathrm{Rot}(\hat w, \theta)\,(x_0 - b),\qquad
\mathrm{Rot}(\hat w, \theta) = I + \sin\theta\,[\hat w]_\times + (1 - \cos\theta)\,[\hat w]_\times^2,\qquad \lambda(\theta) = 0.015\ \text{m}\cdot\frac{\theta}{70^\circ} .
```

Because $`T_1`$ lies on the rotation axis, it does not move in the hand frame: the tool axis keeps passing through it.
The line $`b \to T_1`$ is only $`\alpha \approx 20^\circ`$ off the stalk, so most of the motion wrings the stem and only
part of it bends it:

```math
\beta_{\text{stem}}(\theta) = 2\arcsin\!\big(\sin\alpha\,\sin(\theta/2)\big),
```

(measured: 30° of bend at 85° of turn), and the pluck turns up to 125° in steps of 1.6°. Every direction is first
checked for reach, contacts, the stalk and the crown of the tilting fruit against the other fruits (3 cm margin).
**Backups**, in order: the tilting pluck of version 6 (45–70° about a horizontal axis through $`b`$), the twist about
the fruit axis (80°/s, up to 125°), and a pull of 6 cm along the fruit axis. A leaf root bent towards the
uproot limit, or leaves resisting with more than 200 N, stop a direction.

In the committed evaluation the 49 harvested fruits came off by pluck 25, twist 12 and pull 12.

### Step 10 — Exit through T1

![Step 10: exit](assets/images/step_10_exit.jpg)

After an RCM pluck the hand stays turned and pulls the fruit out **along its present axis**, through T1; turning back
at the picking height would carry the axis 5–7 cm off T1. Then the fruit is lifted above the leaves (heights 0.15 /
0.30 / 0.45 m are tried). A carry guard watches the most loaded leaf root, $`\theta_r`$, and its change per step:

```math
\theta_r + 5\,\max(0, \dot\theta_r) > 0.80\,\theta_{\text{uproot}}\ \ (\theta_{\text{uproot}} = 1.15\ \text{rad})
\ \Rightarrow\ \text{stop, re-plan the carry with the other pull-out direction (once)}.
```

### Step 11 — To the crate and back to standby

![Step 11: to the crate](assets/images/step_11_crate.jpg)

The transport runs on a validated route at the joint speed limit. Fruits are released at the next free place of a
fixed pattern on the crate floor (2 × 3 places in the corners and the middle, then 2 between them):

```math
o_n \in \{(\mp 0.085, \mp 0.145),\ (\pm 0.085, \pm 0.145),\ (\mp 0.085, 0),\ (\pm 0.085, 0),\ (0, \mp 0.0725)\}\ \text{m (crate frame)} .
```

The fruit must stay inside the crate for 0.6 s (`basket_miss`, `fruit_dropped` otherwise). The arm returns to standby,
and the vehicle drives on to the next fruit.

**What "time per fruit" means.** For every harvested fruit
$`T_{\text{observe}\to\text{crate}} = (t_{\text{placed}} - t_{\text{start}}) + c_{\text{compute}}`$: simulated motion time from the first
look until the fruit is verified in the crate, plus the **real** computing time of perception, decision and planning
on the machine that ran the evaluation.

---

## 5. The Diffusion Policy (pretraining 2)

The Diffusion Policy draws only the curve from the jaw tips to T1. It does not choose T2 or T1, and it does not draw
the straight line T1 → T2.

### 5.1 Input: what the student sees (camera only)

**Corridor map, 12 × 9 × 9.** The base curve is divided into 12 equally spaced stations. Around each, a 9 × 9 grid of
3 cm cells is laid across the curve (27 × 27 cm). Every camera leaf point within 0.30 m of the curve goes to its nearest
station and cell; the cell value is $`\min(n, 3)/3`$.

**Thirteen geometry numbers**, in the frame of the gripper at the start: $`L/0.3`$ m (1), direction jaw tips → T1 (3),
arrival direction along T1 → T2 (3), jaw axis at the start (3), jaw axis at the end (3).

![Corridor map](assets/images/dp_corridor_map.png)

![The 13 geometry numbers](assets/images/dp_13_geometry_numbers.png)

### 5.2 Labels: what the teacher knows

The teacher is not a network. It is the tube planner (`plan_tube_path` in `pinesim/decision/tube.py`), run with
**every** leaf segment read from the simulator, including those the camera cannot see. It minimises the objective $`J`$
of step 6 with the **Cross-Entropy Method** over the 16 offsets:

```math
o_k^{(m)} = \operatorname{clip}\Big(\mu_k + \sigma_k \odot \Big(\sum_{q=1}^{3} \gamma_q\,\xi_{q}^{(m)} \sin(q\pi s_k) + 0.15\,\eta_k^{(m)} \sin(\pi s_k)\Big),\ \pm 0.10\ \text{m}\Big),\qquad m = 1..64,
```

```math
\mu \leftarrow 0.5\,\mu + 0.5\,\overline{o}_{\text{elite}},\qquad \sigma \leftarrow \max\big(0.6\,\sigma + 0.4\,\operatorname{std}(o_{\text{elite}}),\ 4\ \text{mm}\big),
```

with $`\gamma = (1, 0.6, 0.3)`$, $`\xi, \eta \sim \mathcal N(0, 1)`$, the best 10 of 64 as the elite, 8 rounds, $`\sigma_0 = 2`$ cm, starting from the base curve (offsets 0). The low
sine modes make neighbouring points move together. During the search the hard rules enter as soft penalties; at the
end the winners of every round and the final mean are scored exactly and the best one becomes the label. The
"unseen space" rule still uses the camera, so the teacher never chooses a path through space the camera did not see,
even though it knows what is there.

![What the teacher knows and what the student sees](assets/images/dp_teacher_vs_student.png)

![The CEM rounds of the teacher](assets/images/dp_teacher_cem.png)

![How one training example is made](assets/images/dp_dataset.png)

Training data: 600 views → 4,748 examples (committed run); validation: 100 views of another field (seed 3033).

### 5.3 Network

The context encoder reads the map (12 stations as channels, two 3 × 3 convolutions with 32 channels, dense 128) and the
13 numbers (dense 64), and mixes them into a 128-number context $`h`$. The noise predictor is a 3 × 256 MLP on
$`[\,x_t,\ \gamma(t),\ h\,]`$ (16 + 32 + 128 inputs) with SiLU activations and 16 outputs; $`\gamma(t)`$ is a 32-number
sinusoidal step encoding. 551,248 weights in total.

![The network](assets/images/dp_network.png)

### 5.4 Training (DDPM, ε-prediction)

Cosine schedule with $`T = 50`$ steps and $`s = 0.008`$:

```math
\bar\alpha_t = \frac{f(t)}{f(0)},\quad f(t) = \cos^2\!\Big(\frac{t/T + s}{1 + s}\cdot\frac{\pi}{2}\Big),\qquad \beta_t = \operatorname{clip}\Big(1 - \frac{\bar\alpha_t}{\bar\alpha_{t-1}},\ 10^{-4},\ 0.999\Big).
```

For a label $`x_0`$ (the teacher's 16 offsets, in units of 4 cm), a random step $`t`$ and noise $`\varepsilon \sim \mathcal N(0, I)`$:

```math
x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\varepsilon,\qquad
\mathcal L(\theta) = \mathbb E_{x_0, t, \varepsilon}\big\lVert \varepsilon - \varepsilon_\theta(x_t, t, h)\big\rVert^2 .
```

AdamW (learning rate $`10^{-3}`$ with cosine decay, weight decay $`10^{-5}`$), batch 128, 300 epochs, every example also
mirrored left ↔ right. Committed run: 259 s, final loss 0.028.

![Noise and the corrupted label](assets/images/dp_noise.png)

![One training step](assets/images/dp_training_step.png)

### 5.5 Sampling (DDIM, 10 steps)

Starting from $`x \sim \mathcal N(0, I)`$ at the steps $`t_i = \operatorname{round}(\operatorname{linspace}(49, 0, 10))`$:

```math
\hat x_0 = \operatorname{clip}\!\Big(\frac{x_{t_i} - \sqrt{1 - \bar\alpha_{t_i}}\,\varepsilon_\theta(x_{t_i}, t_i, h)}{\sqrt{\bar\alpha_{t_i}}},\ -3,\ 3\Big),\qquad
x_{t_{i+1}} = \sqrt{\bar\alpha_{t_{i+1}}}\,\hat x_0 + \sqrt{1 - \bar\alpha_{t_{i+1}}}\,\varepsilon_\theta(x_{t_i}, t_i, h),
```

and the offsets are $`0.04\,\hat x_0`$ m. Sixteen samples per candidate start from different noise, so they give
different paths; all of them are scored with the tube objective using the **camera** leaves.

![Sixteen paths drawn by the committed model](assets/images/dp_sampling_16_paths.png)

### 5.6 Validation (committed model `models/path_diffusion.pt`, 250 candidates of another field, scored with the true leaves)

| Path source | Tube score | Passes the tube rules | Time per candidate |
|---|---|---|---|
| Base curve | 0.1191 | 98 % | — |
| Teacher (CEM) | 0.1120 | 100 % | 283 ms |
| **Diffusion** | **0.1144** | 100 % | **12 ms** |
| Teacher label in the data | 0.1095 | 100 % | — |

![Validation](assets/images/dp_validation.png)

The model is 24 × faster than the teacher and 4 % better than the base curve, but it cannot be better than its teacher.
In the 60-plant evaluation the path was re-drawn 237 times and never switched (0.16 s per re-draw).

---

## 6. The residual SAC policy

### 6.1 Composition

```math
a = \operatorname{clip}\big(a^{\text{ref}} + g\cdot s\odot a^{\text{SAC}},\ -1,\ 1\big),\qquad s = 0.15 .
```

With $`a^{\text{SAC}} = 0`$ the robot is exactly the reference controller; the correction is at most 7.5 mm and
0.012 rad per step. Before the arm, the command passes a **progress floor** (the component along
$`a_p^{\text{ref}}`$ stays ≥ 25 % of $`\lVert a_p^{\text{ref}}\rVert`$), the speed limiter, and a **safety shield** that
replaces a step that would collide (−0.5 reward per replaced step). A watchdog switches the residual off for the rest
of a phase after 60 steps without progress or 3 shield interventions.

![The residual composition](assets/images/sac_residual.png)

### 6.2 Where the correction acts

| Situation | Gate $`g`$ |
|---|---|
| Move to T1 | 1 (full) |
| Line, T1 → 7 cm before T2 | translation along the tool axis: 1; sideways: $`w(d) = \operatorname{clip}\big((d - 0.06)/0.06,\ 0,\ 1\big)`$ with $`d`$ the tip depth past T1; rotation: 0 (RCM lock) |
| Last 7 cm | motion off; the along-axis wish becomes the depth vote (±1 cm) |
| Grip, pick, exit, lift, carry | 0 (reference only) |

![Gating along the cycle and on the line](assets/images/sac_gating.png)

### 6.3 Markov decision process

**Action** $`a \in [-1, 1]^6`$ (20 ms, 50 Hz). **Observation**: 63 numbers, the same layout as since Mission 3 of the
earlier projects, so weights transfer; normalised with running statistics,
$`\hat o = \operatorname{clip}\big((o - \mu)/\sqrt{\sigma^2 + 10^{-8}},\ -10,\ 10\big)`$, which are stored in the ONNX graph.

| Field | Size | Meaning |
|---|---|---|
| `rel_target` | 3 | end of the active route piece − TCP |
| `q`, `qd` | 6 + 6 | joint angles and velocities |
| `tcp_pos`, `tcp_rot6` | 3 + 6 | TCP position; first two columns of the rotation matrix |
| `manip` | 1 | manipulability |
| `prev_action` | 6 | previous SAC output |
| `time_left`, `phase` | 1 + 1 | remaining step budget, phase id |
| `path_dir`, `cross_track_vec`, `path_progress` | 3 + 3 + 1 | geometry of the route piece |
| `obs_rel`, `obs_dist` | 12 + 4 | 3 nearest camera leaf points (vector, distance); slot 4 = wrist force |
| `min_clearance` | 1 | smallest robot–leaf distance |
| `ref_action` | 6 | what the reference controller would do now |

![The 63 inputs](assets/images/sac_observation_63.png)

**Reward per step** ($`d_t`$ distance to the end of the route piece, $`d_\perp`$ cross-track distance, $`e_{\text{RCM}}`$ pivot
error, $`E_{\text{leaf}}`$ leaf bending energy):

```math
\begin{aligned}
r_t = {}& -0.02 - 0.05\,d_t + 20\,(d_{t-1} - d_t) - 0.05\,\lVert a_t - a_{t-1}\rVert^2 \\
& - 150\min(d_\perp, 0.08)^2 - 150\min(e_{\text{RCM}}, 0.08)^2 - 0.5\,\theta_{\text{err}} \\
& - 0.15\min\!\Big(\frac{E_{\text{leaf}}}{0.1\ \text{J}},\ 3\Big) - 0.5\,\mathbb 1_{\text{shield}},
\end{aligned}
```

where the cross-track, RCM and orientation terms apply on the line. **Events:** next phase +5, fruit gripped +10, stem
broken +10, fruit in the crate +60, all done and back home +30, new leaf damage −5, any failure −40 (once), plus −10 for a
collision, −20 for plant damage (leaf torn out, stalk or other fruit hit, fruit knocked off), −10 for a dropped fruit.

![Reward of the training episodes](assets/images/sac_reward_breakdown.png)

### 6.4 SAC objective and the anchor

SAC maximises $`\mathbb E\big[\sum_t \gamma^t\big(r_t + \alpha\,\mathcal H(\pi(\cdot\mid s_t))\big)\big]`$ with a tanh-squashed Gaussian
actor and two critics with target networks:

```math
J_Q(\psi_i) = \mathbb E\Big[\tfrac12\Big(Q_{\psi_i}(s, a) - r - \gamma\big(\min_j Q_{\bar\psi_j}(s', \tilde a') - \alpha\log\pi_\phi(\tilde a'\mid s')\big)\Big)^2\Big],\qquad
\bar\psi \leftarrow \tau\psi + (1 - \tau)\bar\psi,
```

```math
J_\pi(\phi) = \mathbb E\Big[\alpha\log\pi_\phi(\tilde a\mid s) - \min_i Q_{\psi_i}(s, \tilde a)\Big]
+ w_t\,\overline{\lvert Q\rvert}\;\mathbb E\big[(\tanh\mu_\phi(s) - a_{\text{prior}}(s))^2\big],
```

```math
w_t = \max\!\Big(0.5,\ 5\,\big(1 - \tfrac{t - t_0}{30\,000}\big)\Big),\qquad
J(\alpha) = \mathbb E\big[-\alpha\,(\log\pi_\phi(\tilde a\mid s) + \bar{\mathcal H})\big],\ \ \bar{\mathcal H} = -6,\ \ \alpha \le 0.02 .
```

The **anchor** pulls the actor toward $`a_{\text{prior}}`$ (the transferred policy) and never drops below 0.5, so a short
run cannot drift. The first 1,500 steps only collect experience; until step 3,000 only the critics learn
($`t_0`$ = first actor update).

| Setting | Value |
|---|---|
| Library | Stable-Baselines3 (with the trainer of `pinesim/vendor/trainer.py`) |
| Networks | actor and critics 256-256, ReLU |
| Learning rate / buffer / batch | 1.5 · 10⁻⁴ / 300,000 / 256 |
| $`\gamma`$ / $`\tau`$ / train frequency | 0.99 / 0.005 / every 2 steps |
| Entropy | automatic, start 0.005, max 0.02, target −6; initial log σ = −1.6 |
| Start | hidden layers and normalisation from version 6 (`checkpoints/v6_init`), output layer reset near zero |
| Disturbances | 60 % of training episodes: leaf gusts (0.6 /s, 6–14°, 0.25–0.6 s), vehicle shake (500 N, 300 N m, 0.25 s) |
| Checkpoint choice | every 5,000 steps on 3 validation seeds (797400–797402); best → ONNX (`models/harvest_v1.onnx`, checked to 10⁻⁴) |

![Disturbances](assets/images/sac_disturbances.png)

![Training schedule and validation of the committed run](assets/images/sac_training_eval.png)

---

## 7. Results

**Realistic field, 2 × 30 plants, pluck harvest.**

| Run | Without SAC | With SAC |
|---|---|---|
| 60 plants, development machine | 54 / 60 | 55 / 60 |
| 24 plants with disturbances, development machine | 21 / 24 | 24 / 24 |
| 60 plants, own run (`outputs/eval/sac_summary.json`) | not run | **49 / 60 (81.7 %)** |

**Own run in detail.** 70 sessions (including repeats), 55 grips, 50 stems broken, 49 fruits in the crates; 2 damage
events, 40 leaf damage events. Time per fruit (observe → crate) 25.6 s mean, 24.8 s median, 39.1 s maximum; with
repeats 29.8 s mean; whole run 37.0 s per fruit including driving, returning and failed fruits. RCM pivot error on
the line 4.7 mm mean, 16.6 mm maximum. SAC depth vote 0.11 mm mean, 0.4 mm maximum.

![Results and the 11 fruits that were not harvested](assets/images/field_results.png)

Of the 11 fruits not harvested, 6 failed in planning (no T1 candidate 3, no arm path 2, infeasible route 1) and 5 in
the grip or pick (slipped while pulling 2, fruit dropped 1, grip slipped 1, grasp missed 1).

**Reading the SAC numbers.** 79 / 84 against 75 / 84 on the development machine is within chance; each checkpoint
check uses only 3 episodes; in the committed run the best checkpoint was the first one (5,000 steps) and later checks went up and
down without a trend. The vehicle shake moves the jaw tips by only 1–2 mm, so there is little for the correction to fix.

---

## 8. Main parameters

| Group | Key (file) | Value |
|---|---|---|
| Shoulder grid | `band.grid`, `height_range`, `half_angle_deg` (common.yaml) | 8 × 8, 0.50–0.925, ±60° |
| Entry | `band.entry_distance`, `elevations_deg`, `fallback_elevations_deg` | 0.20 m, [10, 20, 35]°, [50]° |
| Clearances | `band.min_other_clearance`, `min_other_body_clearance` | 0.03 m, 0.01 m |
| Tube | `tube.gripper_width`, `gripper_thickness`, `body_length`, `margin` | 0.188, 0.060, 0.20, 0.012 m |
| Tube rules | `tube.max_leaf_bend_deg`, `max_unseen`, `min_bend_radius` | 17°, 10 %, 0.05 m |
| Path | `tube.n_mid`, `max_offset`, `end_tangent`, `fade_out` | 8, 0.10 m, 0.35, 0.25 |
| Sampler | `path.sampler`, `samples`, `max_validate` | diffusion, 16, 6 |
| Re-draw | `path.replan_hz`, `replan_samples`, `replan_gain` | 12.5 Hz, 6, 0.15 |
| RCM | `tube.rcm`, `rcm_entry`, `rcm_lag` | on, (1.2 cm, 4°), (3°, 8°, 0.1) |
| Pre-grasp | `band.pregrasp`, `policy.final_speed` (harvest.yaml) | 0.07 m, 0.10 m/s |
| Residual | `policy.residual_scale_pos/rot`, `progress_min`, `depth_authority` | 0.15, 0.25, 0.010 m |
| Pluck | `harvest.pluck.direction`, `rcm_max_deg`, `rcm_step_deg` | rcm, 125°, 1.6° |
| Stem | `plant.stem.break_force_range`, `break_torque_range`, `break_bend_deg_range` | 60–120 N, 0.8–2.0 N m, 35–50° |
| Leaves | `limits.leaf_uproot_rad`, `leaf_damage_rad` | 1.15 rad, 0.9 rad |

---

## 9. Project structure

```
PineSim_HarvestField/
├── configs/            common.yaml (all versions) + harvest.yaml (the v7 mission)
├── pinesim/
│   ├── vision/         camera, U-Net (segnet.py), point cloud and fruit fit (perception.py)
│   ├── decision/       align.py (aim), band.py (T2, T1), tube.py (tube objective, CEM teacher, RCM frames),
│   │                   path_diffusion.py (corridor features, network, DDIM sampler)
│   ├── control/        reference.py (pure pursuit), arm.py (IK, joint limits, RCM servo), curved.py (v7 plan), planner.py
│   ├── envs/           harvest_env.py (the whole cycle, residual, reward), xgh_env.py, vehicle_env.py
│   ├── rl/             train.py, policy.py
│   ├── vendor/         IK solver, SAC trainer, transfer, ONNX export (from abc_SAC_xyzBOT)
│   ├── model/          MuJoCo scene builders (light and realistic)
│   ├── plant.py, lod.py, vehicle.py, disturbance.py, timing.py, sim.py
│   └── viz/            Meshcat HTML recorder and scenery
├── pretrain/           make_seg_dataset.py, train_seg.py, make_path_dataset.py, train_path_diffusion.py
├── scripts/            run_all.sh, train.py, eval.py, eval_sections.py, export_onnx.py, plot_training.py, ...
├── tests/              geometry, scene, pluck, disturbance and learned-model tests
├── models/             seg_unet.pt, path_diffusion.pt, harvest_v1.onnx (+ .json)
├── checkpoints/        harvest/ (SAC run, logs), v6_init/ (start weights)
├── outputs/            pretrain/ (datasets, metrics), eval/ (60-plant evaluation)
├── assets_xgh/         vehicle, gripper, pineapple and scenery meshes
├── assets/images/      the pictures of this README
└── model_explainer.mp4 the eleven steps as a short video
```

---

## 10. Installation and usage

```bash
conda create -n mujoco_env python=3.10 -y && conda activate mujoco_env
pip install -r requirements.txt
export MUJOCO_GL=egl            # or osmesa without a GPU
```

**Tests** (a ROS 2 installation loads a pytest plugin automatically; switch plugin autoloading off):

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests
```

**The whole chain** (steps whose result already exists are skipped):

```bash
scripts/run_all.sh 20000 1      # SAC steps, parallel environments
```

**Step by step:**

```bash
# pretraining 1: pixel classifier
python pretrain/make_seg_dataset.py --n 1400 --out outputs/pretrain/seg/train.npz
python pretrain/make_seg_dataset.py --n 200  --out outputs/pretrain/seg/val.npz --seed 7001 --field-seed 3033
python pretrain/train_seg.py --epochs 8

# pretraining 2: path diffusion
python pretrain/make_path_dataset.py --views 600 --out outputs/pretrain/path/train.npz --seed 1
python pretrain/make_path_dataset.py --views 100 --out outputs/pretrain/path/val.npz --seed 7001 --field-seed 3033
python pretrain/train_path_diffusion.py --points 8

# residual SAC (starts from checkpoints/v6_init when it exists)
python scripts/train.py --timesteps 20000 --n-envs 1

# realistic evaluation in sections of 12 plants, then the summary
python scripts/eval_sections.py run --harvest pluck --onnx models/harvest_v1.onnx --tag-prefix sac --no-html
python scripts/eval_sections.py merge --tag-prefix sac

# one recorded run with the Meshcat HTML (first 12 plants)
python scripts/eval.py --harvest pluck --plants-per-row 6 --tag demo --onnx models/harvest_v1.onnx
```

Without `--onnx` the reference controller runs alone. Configuration values can be changed on the command line, for
example `--set disturbance.enabled=true`.

---

## 11. Towards a real robot

![Road to the real robot](assets/images/sim_to_real_roadmap.png)

* **Ready:** the cycle, the T2 / T1 / line geometry, the tube objective, the RCM rule, the reference controller, and
  the separation of data (the robot never uses simulator data while it works).
* **Needs adjusting:** the vision model (real photos and labels), camera calibration and depth noise in sunlight, the
  real gripper size in the tube, the Diffusion Policy data (either keep simulated data if the real camera gives
  similar leaf points, or 3D-scan real plants for the teacher), the stalk break values, the arm speed; SAC off at first.
* **To be built:** the driver layer to the real arm (ROS 2), force or touch sensing in the gripper, vehicle
  localisation, a collision model of the real carrier and crates, operational safety, real data and labels.

Suggested order: digital twin → real vision → bench test on one plant → stalk tests → one row with the vehicle still
(SAC off) → vehicle moving → retrain the Diffusion Policy, then SAC. The 82–92 % success and 25–30 s per fruit hold only
in simulation.

---

## 12. Limitations

* The path model improves the base curve by only 4 % and cannot beat its teacher; errors of the tube rules are
  imitated too. It knows where hidden leaves *usually* are, not where a particular leaf is.
* The receding-horizon re-draw never changed a path in the tests.
* The residual SAC has not been shown to beat the reference controller; it does not yet adjust the grip pose or the
  compliance of the pick.
* Leaves are rigid chains of hinged segments, and leaves do not collide with the fruits.
* Both pretrained models have seen only simulated images and leaves.

---

## 13. Acknowledgements and license

* Built on [MuJoCo](https://mujoco.org), [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3),
  [PyTorch](https://pytorch.org), [Drake](https://drake.mit.edu) (Meshcat), [Gymnasium](https://gymnasium.farama.org)
  and ONNX Runtime.
* Earlier projects of the author: [ABC_XYZbot](https://github.com/Nagisa-ws/ABC_XYZbot),
  [abc_SAC_xyzBOT](https://github.com/Nagisa-ws/abc_SAC_xyzBOT) (IK solver, SAC trainer, weight transfer, ONNX export,
  `third_party/`) and [Pineapple-Harvest-Festival](https://github.com/Nagisa-ws/Pineapple-Harvest-Festival) (version 6).
* Robot, gripper, carrier, pineapple and scenery meshes are third-party assets collected by the author; each keeps the
  license of its source.
* **License.** This repository does not contain a license file for its own code yet; until one is added, the usual
  copyright rules apply.
