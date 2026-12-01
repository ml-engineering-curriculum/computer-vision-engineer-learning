# mod-104-3d-vision-nerf-and-gaussian-splatting: 3D Vision — Depth, Point Clouds, NeRF, 3D Gaussian Splatting, and SLAM

> Scaffolded by `aicg org execute-plan`. Lecture chapters and exercise content are authored on subsequent autonomous cycles.

**Estimated effort:** 22 hours

## Learning objectives

- Read Hartley & Zisserman chapters 1-9 at engineer depth — multi-view geometry, camera models, triangulation, bundle adjustment — and use OpenCV + Kornia as the differentiable-CV reference implementation
- Ship monocular, stereo, and multi-view depth estimation; ship optical flow (RAFT family) at production quality
- Ship structure-from-motion with COLMAP, and visual-inertial SLAM with ORB-SLAM3 — knowing when to reach for each
- Ship point-cloud deep learning — PointNet / PointNet++, Point Transformer / Point Transformer V3, sparse voxel networks (MinkowskiEngine / SparseConvNet) — and know their relative strengths for LiDAR vs. RGBD data
- Ship NeRF (Instant-NGP + nerfstudio) and 3D Gaussian Splatting (gsplat + related) for scene reconstruction; defend the staff-level choice between them per quality / compute / render-latency budget
- Coordinate with the downstream autonomy / robotics team on the perception-contract handoff (deep controls / motion-planning depth is linked out to a `robotics-controls-engineer` track if ever bootstrapped)

## Structure

- `01-…md` … `0N-…md`: lecture chapters.
- `exercises/`: per-exercise prompts.
- `labs/`: long-form hands-on labs.
- `quizzes/`: knowledge checks.
- `resources.md`: external references.
