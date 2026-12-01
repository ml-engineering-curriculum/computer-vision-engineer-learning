# Peer Coordination — The Perception Contract to the Autonomy / Robotics Team

## Why this matters

Everything this module ships — a monocular depth stream, a stereo depth map, a SLAM pose, a 3D point cloud, a reconstructed NeRF or 3DGS scene — is **not the product**. It is the **input** to a downstream autonomy / robotics peer: a motion planner, a controller, a grasp pose estimator, a mapping-and-localisation engine. The deep motion-planning, trajectory-optimisation, and state-estimation scope lives in a **separate role** — a (not-yet-bootstrapped in this org) `robotics-controls-engineer` track — and the staff-altitude failure mode is to blur the boundary.

A staff CV engineer owns:
- The **perception contract** — what is published, in what frame, with what uncertainty, with what lifecycle state, at what cadence.
- The **failure-mode taxonomy** and the semantics of each state (healthy / degraded / failed).
- The **observability signals** that let the consumer monitor the input.

The peer owns:
- State estimation fusion, Kalman-filter design, factor graphs.
- Model-predictive control, trajectory optimisation, path planning, grasp planning.
- Safety case, actuation, control allocation.

This chapter writes the contract that lives at the boundary and points at where the deep peer scope goes.

## The downstream consumers — know who you are handing to

| Consumer | What they need | What they tolerate |
|---|---|---|
| Visual-servoing manipulator | 6-DoF pose of target object at 30+ Hz with covariance | ~50 ms stale pose; no missed frames in grasp phase |
| Mobile robot navigator | 2D cost map or 3D occupancy at 5–10 Hz; ego-pose at 30+ Hz | Occasional dropouts; needs lifecycle state |
| ADAS / AV motion planner | 3D object list (box + velocity + class), ego pose, drivable area | Hard-real-time; missed frames = safety-critical event |
| Drone controller | 6-DoF pose + obstacle map at 100+ Hz | Hard-real-time; latency floor is the control loop |
| AR headset renderer | 6-DoF pose at 90–120 Hz with predicted next-frame | Microseconds matter; jitter is more painful than latency |
| Simulator rendering NeRF/3DGS | Scene representation + texture / BRDF query API | Offline; peak quality matters more than latency |

Each row implies a different contract. Do not ship the ADAS contract to the AR team.

## What a perception contract specifies

The contract is a schema'd, versioned, reviewed document. The eight fields a staff-level contract carries:

```yaml
perception-contract/v1
# -------------------------------------
# Identity & lifecycle
# -------------------------------------
module_id:     "perception-depth-and-pose"
version:       "1.4.2"
produced_by:   "cv-engineer:<owner>"
consumed_by:   "autonomy-planner:<peer>"
git_sha:       "<pinned>"

# -------------------------------------
# Published topics / outputs
# -------------------------------------
outputs:
  - name:        "pose"
    type:        "nav_msgs/Odometry"           # or protobuf / IDL equivalent
    frame:       "camera_body"                 # name of the pose frame
    rate_hz:     30
    covariance:  "6x6 PSD, in [m, rad] units, populated from SLAM back-end"
    lifecycle:   "INIT|TRACKING_OK|TRACKING_LOST|RELOCALIZING|MAP_MERGING"
    timestamp:   "stamped at sensor acquisition time, monotonic hardware clock"

  - name:        "depth"
    type:        "sensor_msgs/Image"
    encoding:    "32FC1 metres, NaN = invalid"
    frame:       "camera_body"
    rate_hz:     15
    confidence:  "paired topic /depth_conf, 32FC1 in [0, 1]"

  - name:        "pointcloud"
    type:        "sensor_msgs/PointCloud2"
    frame:       "world"
    rate_hz:     10
    schema:      "xyz intensity timestamp class(uint8) conf(float)"

# -------------------------------------
# Coordinate conventions
# -------------------------------------
conventions:
  handedness:    "right-handed"
  camera_axes:   "+x right, +y down, +z forward (OpenCV)"
  pose_direction: "world-to-body"
  units:         "metres, radians, seconds"
  rotation:      "quaternion (w, x, y, z)"
  time_base:     "monotonic steady_clock, published in /tf"

# -------------------------------------
# Latency & staleness guarantees
# -------------------------------------
latency:
  pose_p99_ms:        30
  depth_p99_ms:       80
  pointcloud_p99_ms:  120
  staleness_sentinel: "if last-message age > 2× rate, consumer treats as stale"

# -------------------------------------
# Uncertainty & calibration contract
# -------------------------------------
uncertainty:
  pose_covariance:     "populated from SLAM; 6x6 PSD"
  depth_confidence:    "per-pixel [0,1], from stereo LR consistency + mono prior ensemble"
  object_score:        "calibrated probability, Brier score reported quarterly"
calibration:
  camera_intrinsics:   "./calib/<serial>.yaml, sha256:…"
  imu_extrinsics:      "./calib/<serial>-imu.yaml, sha256:…"
  staleness_days_max:  30

# -------------------------------------
# Failure modes & health signals
# -------------------------------------
failure_modes:
  - name:      "tracking_lost"
    detected_by: "SLAM lifecycle state"
    emits:     "/health 'TRACKING_LOST'; pose covariance → ∞ in specified fields"
  - name:      "calibration_drift"
    detected_by: "rectification residual > 2× baseline"
    emits:     "/health 'CALIB_DRIFT'; depth confidence halved"
  - name:      "sensor_dropout"
    detected_by: "no frame for 2× rate"
    emits:     "/health 'SENSOR_DROPOUT'"

# -------------------------------------
# Data regime the module was trained / tuned on
# -------------------------------------
operating_envelope:
  illumination: "50–100k lux outdoor, 100–1000 lux indoor"
  weather:      "dry, light rain; NOT: snow, fog > 10 m visibility"
  motion:       "max ego-vel 2 m/s linear, 1 rad/s angular (above → degraded)"
  temperature:  "0–50 °C ambient"

# -------------------------------------
# Ownership
# -------------------------------------
ownership:
  perception_owner:          "<name>, cv-engineer, L40"
  consumer_owner:            "<name>, autonomy-engineer, peer track"
  escalation_path:           "<channel>"
  review_cadence:            "every integration release"
```

Keep this file **versioned in git**, reviewed on every interface change, and referenced by every bug report at the interface.

## The five load-bearing clauses

### 1. Lifecycle state is first-class

Downstream consumers plan **differently** when perception is initialising, tracking, lost, or relocalising. Publishing only `pose + covariance` silently absorbs this complexity. Expose it:

- `INIT` — module is starting; no pose / depth / cloud yet.
- `TRACKING_OK` — healthy; all guarantees hold.
- `DEGRADED` — quality signal below threshold; output still valid but confidence lower (e.g., low-feature environment, bright-light saturation).
- `TRACKING_LOST` — no pose available; downstream must fall back to dead-reckoning / wheel odometry / IMU alone.
- `RELOCALIZING` — searching for pose in existing map; downstream should stop moving if safety requires.
- `MAP_MERGING` — loop closure in progress; expect a pose jump within the next N frames (ORB-SLAM3 Atlas pattern from chapter 06).

### 2. Pose covariance, not just pose

A 6-DoF pose without a 6×6 covariance is a bug report waiting to happen. Even a diagonal `diag(σ_x, σ_y, σ_z, σ_rx, σ_ry, σ_rz)` is more useful than nothing. Default to: populate from SLAM back-end if available; inflate for `DEGRADED` / `RELOCALIZING` states; set to `∞` for `TRACKING_LOST`.

Downstream state estimators (EKF, UKF, factor graph) **require** this. The peer cannot build an un-biased fused estimator from uncertain measurements without knowing the uncertainty.

### 3. Timestamps on one monotonic clock

Every topic — image, IMU, depth, pointcloud, pose, map update — stamps `t = sensor-acquisition-time` on a **single monotonic hardware clock**. NTP / wall clock is not sufficient. Clock drift between sensors is the second-most-common bug at this boundary (after coordinate convention, chapter 02).

Mechanical fix: hardware trigger / PTP-synchronised sensors; software fallback: timestamp reconciliation at the driver layer with explicit offsets published in the contract.

### 4. The `odom` vs `map` frame separation

Loop closures and map merges cause **pose jumps**. A downstream controller tracking a locally-smooth position will chatter when a 10 cm snap arrives. The ROS `tf` convention solves this cleanly:

- `odom` frame: smooth, drifts over time, no jumps. Use for short-horizon control.
- `map` frame: globally consistent, can jump on loop closure. Use for long-horizon planning.
- The transform `map → odom` absorbs the jumps.

Even on non-ROS stacks, publish both frames. Document this in the contract. Chapter 06 flagged this; here it is the contract clause.

### 5. Operating envelope = the "do not operate outside this" clause

A perception module trained on daytime captures will underperform at night. A stereo module calibrated on a 20 °C-baseline rig will drift past 40 °C. State **where** the module is calibrated for; state **what** happens outside. Downstream consumers plan around the envelope; a pass-through "we trained on X" is not enough — the envelope is the operational guarantee.

## Peer-of-peer: what the robotics-controls-engineer track would own

A fully-bootstrapped robotics-controls engineer peer (not currently in this org) would own the deep fusion + control scope that this chapter's contract is a boundary against. For context — what you are handing *to*, so you can draw the line cleanly:

### State estimation beyond SLAM

- **EKF / UKF design** for fusing wheel odometry + IMU + GPS + SLAM pose. [Sola, "Quaternion kinematics for the error-state Kalman filter," arXiv:1711.02508](https://arxiv.org/abs/1711.02508) is the reference.
- **Factor graphs** via [GTSAM](https://gtsam.org/) / [iSAM2](https://www.cs.cmu.edu/~kaess/pub/Kaess12ijrr.pdf) for probabilistic multi-sensor fusion over time.
- **Robust estimation** — M-estimators, Switchable Constraints, Dynamic Covariance Scaling.

### Planning + control

- **Motion planning** — graph-based (A*, D*, RRT, PRM); optimisation-based (CHOMP, TrajOpt); learning-based (end-to-end DRL, world-model RL).
- **MPC** (Model-Predictive Control) — [Boyd & Vandenberghe, "Convex Optimization"](https://web.stanford.edu/~boyd/cvxbook/); [OSQP](https://osqp.org/), [acados](https://docs.acados.org/).
- **Control allocation** — actuator limits, effort balancing, actuator failure handling.

### Safety case + certification

- ISO 26262 (ADAS), ISO 10218 (industrial robots), FDA 510(k) (medical robotics) — each imposes a different safety-case structure on the full perception + control stack. The CV engineer contributes the perception half; the peer closes the loop and owns the certification evidence.

### Reference reading (for CV engineers who want to understand what they're handing to)

- [Siciliano & Khatib (eds.), *Springer Handbook of Robotics* (2nd ed., 2016)](https://link.springer.com/referencework/10.1007/978-3-319-32552-1).
- [Thrun, Burgard, Fox — *Probabilistic Robotics* (MIT Press, 2005)](https://mitpress.mit.edu/9780262201629/probabilistic-robotics/).
- [Lynch & Park — *Modern Robotics: Mechanics, Planning, and Control* (Cambridge 2017)](https://hades.mech.northwestern.edu/index.php/Modern_Robotics) — free online textbook + lectures.
- [Barfoot — *State Estimation for Robotics* (Cambridge 2017)](http://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser17.pdf) — free open PDF; the modern robotics-state-estimation reference.

These are the texts the peer would carry; **read the first chapter of each so you can defend the boundary intelligently**.

## The simulation / data-gen handoff — a growing seam

A newer shape of handoff: the CV engineer produces a **NeRF / 3DGS / mesh asset** (chapters 08–09) that the autonomy team **renders synthetic training data from**. The contract shape shifts:

- No longer live frames; now a static asset + a render API.
- Latency becomes quality (per-frame render quality under arbitrary camera / LiDAR trajectory).
- Covariance becomes coverage (what region of the scene was reconstructed well enough to render).
- The asset's operating envelope = the **capture** conditions; render outside implies extrapolation that should be flagged.

Reference pipeline for this handoff: NVIDIA Omniverse + [Replicator](https://developer.nvidia.com/omniverse/replicator), AirSim, CARLA + NeRF/3DGS plugins, academic examples like [UniSim](https://arxiv.org/abs/2308.01898), [NeuralSim](https://neural-sim.github.io/).

## Observability — the three signals you ship alongside the contract

A contract without monitoring is theatre. Every production CV perception module ships with three standardised observability signals:

1. **Health heartbeat.** A periodic `/health` topic / metric emitting lifecycle state + reason. Missing = assume down.
2. **Quality scalars.** Rolling-window scalars for pose covariance trace, depth confidence mean, feature count, loop-closure count, rectification residual. Each with alarms at 2× nominal.
3. **Golden-path dashboards.** A pre-built Grafana / Chronograf board specific to this module that shows all three signals side by side. The peer looks at this dashboard first when debugging the stack.

Chapter 07 of mod-108 (robustness + evaluation) builds on this signal plumbing; this chapter is where the signals are *contracted* to be emitted.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Thrun, Burgard, Fox — [*Probabilistic Robotics* (2005, MIT Press)](https://mitpress.mit.edu/9780262201629/probabilistic-robotics/) chapters 1-3 | The Bayesian framing that your pose + covariance feeds into | 3 h |
| Barfoot — [*State Estimation for Robotics* (2017, Cambridge)](http://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser17.pdf) chapters 1-4 | Modern robotics state estimation reference | 4 h |
| Sola — [Quaternion kinematics for the error-state KF (2017, arXiv:1711.02508)](https://arxiv.org/abs/1711.02508) | How quaternion perception poses enter a KF | 2 h |
| Lynch & Park — [*Modern Robotics* (2017)](https://hades.mech.northwestern.edu/index.php/Modern_Robotics) chapter 11 (robot motion) | Context on what a planner does with your pose + map | 90 min |
| Furgale et al. — [Kalibr paper (IROS 2013)](https://furgalep.github.io/bib/furgale_iros13.pdf) | Multi-sensor temporal + spatial calibration — the inputs to this contract | 60 min |
| [ROS 2 REP 103 — coordinate frame conventions](https://www.ros.org/reps/rep-0103.html) | The standard axis / unit conventions robotics peers use | 20 min |
| [Autoware architecture](https://autoware.org/) + [Apollo architecture](https://github.com/ApolloAuto/apollo) overviews | Two reference open-source autonomy stacks; see where perception plugs in | 2 h |

## Summary

- Everything this module produces is an **input** to a downstream autonomy / robotics peer; the staff-level artefact at the boundary is the **perception contract**.
- The contract specifies: outputs + schemas, coordinate conventions, latency guarantees, covariance / confidence, lifecycle states, operating envelope, failure modes, ownership.
- Lifecycle state, pose covariance, monotonic timestamps, `odom`/`map` frame separation, and operating envelope are the five load-bearing clauses.
- Simulation / data-gen handoff is a growing seam — a NeRF / 3DGS asset + render API — with a shifted contract shape (coverage replaces covariance).
- Deep state-estimation + control + safety-case scope lives in a (not-yet-bootstrapped) `robotics-controls-engineer` peer track; **read the first chapter of Thrun, Barfoot, and Lynch & Park so you can defend the boundary intelligently**.
- Observability signals — health heartbeat, quality scalars, golden-path dashboard — are shipped **with** the contract, not after it.
