# The Sensor Array, Calibration, and Synchronisation

## Why this matters

Perception models are only as good as the data that reaches block 3 of the stack. Two sensors mounted a centimetre off nominal will project LiDAR returns into the wrong camera pixels, poisoning every fusion head you train on top. Two sensors whose clocks drift by a frame will produce "ghost" motion that no model can predict around. Both failure modes look like model bugs; neither is.

A staff-altitude CV Engineer is expected to have a working mental model of **what each sensor measures, what it misses, what miscalibrates it, and how the team catches that miscalibration in production.** This chapter builds that model. Deeper 3D-geometry depth (multi-view, bundle adjustment, SfM / SLAM) lives in `mod-104`; this chapter stays at the perception-stack altitude.

## The usable sensor array

| Sensor | What it measures | Strengths | Known limits |
|---|---|---|---|
| **RGB camera** | Scene radiance per pixel (via colour filter array + ISP) | Dense, cheap, ubiquitous; carries semantic signal (text, colour, texture) | No metric depth; failure under low light, HDR scenes, lens flare, rolling-shutter distortion |
| **Stereo camera pair** | Per-pixel disparity → depth via triangulation | Passive, metric depth with sufficient baseline | Baseline-limited range; failure in texture-less regions; calibration sensitive |
| **RGBD camera** (structured-light, ToF — e.g., Intel RealSense, Azure Kinect) | RGB + per-pixel depth | Dense metric depth indoors at short range | Interference with sunlight (structured light), multi-path error (ToF); short effective range |
| **LiDAR** (spinning or solid-state — e.g., Velodyne, Luminar, Innoviz, Hesai) | 3D point cloud via time-of-flight on IR laser | Accurate long-range metric depth; weather-tolerant vs camera | Expensive; sparse (vs camera); return intensity ≠ reflectance; motion-distorts within a sweep |
| **Radar** (automotive 4D imaging — e.g., [Arbe](https://www.arbe.com/), continental, bosch) | Range + range-rate (Doppler) + azimuth + elevation | Robust in fog / rain / snow; direct velocity measurement | Low angular resolution; multipath; cluttered in urban scenes |
| **IMU** (accelerometer + gyroscope, optionally magnetometer) | Specific force + angular rate | High-rate ego-motion; cheap; works in GNSS denial | Drifts without bounds if integrated; bias + scale factors |
| **GNSS** (GPS / GLONASS / Galileo / BeiDou) | Global position | Absolute localisation | Noisy / unavailable indoors, urban canyons, under tunnels; multipath |
| **Event camera** (e.g., [Prophesee](https://www.prophesee.ai/), iniVation) | Asynchronous per-pixel brightness-change events | Microsecond latency, wide dynamic range | Specialty tooling; sparse unfamiliar data format |
| **Thermal / IR camera** | Longwave infrared radiation | Night / fog / smoke penetration; biometric-signal independent of illumination | Lower resolution; expensive; thermal drift |

Not every system uses all of these. The staff-altitude call is picking the smallest sensor set that meets the perception spec at the budget. For AVs this is typically some mix of surround cameras + 4D imaging radar + LiDAR + IMU + GNSS. For robotics it is RGB + stereo or RGBD + IMU. For AR/XR it is global-shutter mono cameras + IMU (visual-inertial SLAM) + sometimes a short-range depth sensor. For medical imaging it is the modality the clinical workflow dictates (DICOM CT / MRI / ultrasound — `mod-111`).

## Calibration: the geometric glue

Two calibration families, both covered classically in Szeliski (ch. 2 — "Image formation") and Hartley & Zisserman (ch. 5–7 — single-view, two-view, multi-view geometry).

### Intrinsic calibration (per sensor)

For a pinhole camera the intrinsic matrix captures focal length, principal point, and the pixel aspect ratio:

```
K = [ fx   0   cx ]
    [  0  fy   cy ]
    [  0   0    1 ]
```

Real lenses deviate from the pinhole model — radial distortion (barrel / pincushion) and tangential distortion. The Brown–Conrady model with coefficients `k1, k2, p1, p2, k3` is the standard; wide-angle and fisheye lenses need the Kannala–Brandt / omnidirectional model. OpenCV's [`cv2.calibrateCamera`](https://docs.opencv.org/) ships both.

```python
# Reference: intrinsic calibration from checkerboard observations.
import cv2
import numpy as np

# object_points: N x K x 3 — 3D corners in the board frame
# image_points:  N x K x 2 — detected corners in the image
reprojection_error, K, dist, rvecs, tvecs = cv2.calibrateCamera(
    object_points, image_points, image_size, None, None,
)
# K is the intrinsic matrix, dist is the distortion vector.
# A good calibration is reprojection_error < ~0.5 px over N > 20 varied views.
```

Stereo pairs add a second intrinsic and a relative extrinsic; LiDAR and radar have their own intrinsic calibration procedures (beam angles, range offsets).

### Extrinsic calibration (sensor-to-sensor)

The 6-DoF rigid transform `[R | t]` that moves points from sensor A's frame to sensor B's frame. For a camera-LiDAR pair the classical approach projects LiDAR points onto camera images and optimises the extrinsic to align edges or a known target (checkerboard, ArUco grid, retroreflector); targetless methods exist but need careful validation.

A clean organisation names its reference frame — often `base_link` or `ego` — and publishes every sensor's extrinsic relative to it. ROS 2's [`tf2`](https://docs.ros.org/en/rolling/Concepts/About-Tf2.html) is the canonical infrastructure for this; the AV community reuses the same pattern even outside ROS.

### Online recalibration

Calibration drifts. Thermal cycling, shocks, warranty-period cable swaps, radial-tyre deformation on an AV — all shift extrinsics by millimetres to centimetres. A production stack needs:

- A **calibration manifest** versioned with every rollout.
- An **online drift monitor** — a background job that estimates residual reprojection error from naturally-moving scene content and alarms when it exceeds a threshold.
- A **recalibration SOP** — the field procedure (or over-the-air remedy, where allowed) that returns the vehicle to spec.

The CV Engineer owns the technical design of all three. Operations typically owns the SOP execution.

## Synchronisation: the temporal glue

Perception fuses multiple sensors; fusion requires that their samples refer to the *same scene state*. Two levels of synchronisation:

### Hardware trigger (gen-lock)

A master clock (often PTP — IEEE 1588 Precision Time Protocol — on a dedicated time-sync Ethernet, or a dedicated GNSS-disciplined clock) issues shutter triggers to every camera simultaneously, phase-locks the LiDAR spin, and timestamps every sensor packet. This is the gold standard. AV platforms, robotics platforms with safety cases, and medical imaging systems all use it.

### Software time alignment

When hardware triggers are not possible (consumer sensor arrays, commodity webcams), the stack timestamps each packet on arrival, uses NTP or PTP to establish a shared epoch, and interpolates / resamples each stream to a common timebase. `mod-104` covers VIO-style sensor-fusion filters that are explicit about time alignment.

The staff-altitude failure mode is assuming "close enough" synchronisation on a high-velocity target. A vehicle moving at 20 m/s displaces 20 mm per millisecond of sync error — enough to put a projected LiDAR point on the wrong pixel at any reasonable image resolution.

## The ISP and the preprocessing contract

Between the raw sensor and the perception model sits the **Image Signal Processor** (ISP) in cameras: demosaic (debayer), lens-shading correction, gamma / tone-mapping, white balance, noise reduction, HDR merge for multi-exposure stacks. Most production stacks use the sensor vendor's ISP (ARM Mali, Qualcomm Spectra, NVIDIA ISP on Jetson) with a tuning table. In regulated verticals — medical, defense, AV safety cases — the ISP tune is part of the evidence package.

Training/inference parity across the ISP is non-negotiable. A model trained on ISP-tuned imagery fed with raw-Bayer or the wrong gamma curve at inference will silently lose tens of mAP points. Chapter 04 pins this to the preprocessing contract.

## A concrete worked example: a small camera + LiDAR + IMU rig

Suppose a small robot has one global-shutter RGB camera, one 16-beam LiDAR, and one IMU. The calibration + sync programme looks like:

1. **Camera intrinsics.** Shoot ~30 checkerboard views covering the field of view. Run `cv2.calibrateCamera`; accept if reprojection error < 0.5 px.
2. **Camera–LiDAR extrinsics.** Place a planar checkerboard visible to both; match plane equations across sensors; minimise point-to-plane residual. Validate by overlaying the projected point cloud on the camera image and sanity-checking edges.
3. **Camera–IMU extrinsics + time offset.** Run a Kalibr-style calibration ([Kalibr](https://github.com/ethz-asl/kalibr) is the common open-source tool) with a shaken checkerboard; estimate the camera–IMU transform and the fixed time offset between the IMU clock and the camera timestamps.
4. **Synchronisation.** If the camera supports an external trigger and the LiDAR exposes a sync pin, wire them to a common microcontroller. Otherwise, use PTP over Ethernet and record the (sensor, timestamp) tuples at arrival; resample at fusion time.
5. **Online monitoring.** A nightly job reprocesses a canary dataset with the latest calibration and the previous shipped calibration, flags any slice where mAP delta exceeds a threshold, and notifies the perception on-call.

This is the sort of plan a staff-altitude CV Engineer is expected to author and defend at a design review — not to execute alone.

## Summary

- The sensor array (RGB / stereo / RGBD / LiDAR / radar / IMU + GNSS + specialty sensors) is a joint design with the perception plan; the staff-altitude call is picking the smallest set that meets the spec.
- Intrinsic calibration models each sensor's internal geometry (focal, principal point, distortion). Extrinsic calibration models the 6-DoF rigid transforms between sensors. Both drift over the device's life and need an online-monitoring SOP.
- Synchronisation is temporal glue. Hardware triggers + PTP are the gold standard; software time alignment is the fallback and is sensitive at high velocity.
- The ISP is part of the perception stack and part of the preprocessing contract. Training/inference parity across the ISP is mandatory.
- Deeper multi-view geometry, SfM, SLAM depth is covered in `mod-104`. This chapter is the sensor-layer altitude the role is expected to defend.
