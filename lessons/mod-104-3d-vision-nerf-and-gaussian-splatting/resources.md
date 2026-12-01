# Resources — mod-104

Curated references for multi-view geometry, calibration, optical flow, depth estimation, SfM, SLAM, point-cloud deep learning, NeRF, 3D Gaussian Splatting, and the perception-contract handoff to the autonomy / robotics peer.

## Classical multi-view geometry

### Textbooks + canonical references

- Hartley, R. & Zisserman, A. [*Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004](https://www.cambridge.org/core/books/multiple-view-geometry-in-computer-vision/0B6F289C78B2B23F596CAA76D3D43F7A). Draft chapters [archived here](https://www.robots.ox.ac.uk/~vgg/hzbook/). The foundational text; chapters 1–9 at engineer depth.
- Szeliski, R. [*Computer Vision: Algorithms and Applications*, 2nd ed., Springer, 2022](https://szeliski.org/Book/). Free online draft. Broader than H&Z; good as a secondary reference.
- Ma, Y. et al. [*An Invitation to 3-D Vision*, Springer, 2004](https://link.springer.com/book/10.1007/978-0-387-21779-6). A cleaner mathematical treatment than H&Z.
- Scaramuzza, D. & Fraundorfer, F. ["Visual Odometry Part I / II" tutorials](https://rpg.ifi.uzh.ch/visual_odometry_tutorial.html), IEEE RAM 2011/2012. Short reference on monocular / stereo VO.

### Key papers

- Nistér, D. ["An Efficient Solution to the Five-Point Relative Pose Problem"](https://doi.org/10.1109/TPAMI.2004.17), IEEE PAMI 2004. The 5-point algorithm every modern SfM / VO uses.
- Barath, D. et al. ["MAGSAC++, a Fast, Reliable and Accurate Robust Estimator"](https://arxiv.org/abs/1912.05909), CVPR 2020.
- Hartley, R. ["In Defense of the Eight-Point Algorithm"](https://doi.org/10.1109/34.601246), IEEE PAMI 1997. The normalization result.
- Zhou, Y. et al. ["On the Continuity of Rotation Representations in Neural Networks"](https://arxiv.org/abs/1812.07035), CVPR 2019. 6D rotation output for neural nets.
- Agarwal, S. et al. ["Building Rome in a Day"](https://grail.cs.washington.edu/rome/rome_paper.pdf), CACM 2011. The Schur-complement trick at scale.
- Triggs, B. et al. ["Bundle Adjustment — A Modern Synthesis"](https://link.springer.com/chapter/10.1007/3-540-44480-7_21), ICCV Workshop 1999. The reference BA chapter.

## Camera calibration + distortion

- Zhang, Z. ["A Flexible New Technique for Camera Calibration"](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr98-71.pdf), IEEE PAMI 2000. Zhang's method.
- Kannala, J. & Brandt, S. ["A Generic Camera Model and Calibration Method for Conventional, Wide-Angle and Fish-Eye Lenses"](https://users.aalto.fi/~kannalj1/publications/calibration.pdf), IEEE PAMI 2006.
- Scaramuzza, D. [OCamCalib omnidirectional camera calibration](https://sites.google.com/site/scarabotix/ocamcalib-omnidirectional-camera-calibration-toolbox-for-matlab).
- Furgale, P., Rehder, J., Siegwart, R. ["Unified Temporal and Spatial Calibration for Multi-Sensor Systems"](https://furgalep.github.io/bib/furgale_iros13.pdf), IROS 2013. Kalibr paper.

## Core libraries

- [OpenCV](https://opencv.org/) ([docs](https://docs.opencv.org/4.x/), [`calib3d` module](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)). Imperative reference.
- Riba, E. et al. ["Kornia: an Open Source Differentiable Computer Vision Library for PyTorch"](https://arxiv.org/abs/1910.02190), WACV 2020. [`kornia` on GitHub](https://github.com/kornia/kornia); [docs](https://kornia.readthedocs.io/).
- [Ceres Solver](http://ceres-solver.org/) + [docs](https://ceres-solver.org/ceres-solver.pdf). Reference non-linear least squares + BA.
- [g2o](https://github.com/RainerKuemmerle/g2o). ORB-SLAM3's BA backend.
- [GTSAM](https://gtsam.org/). Factor graphs; iSAM2.
- [Sophus](https://github.com/strasdat/Sophus), [theseus](https://github.com/facebookresearch/theseus), [pypose](https://github.com/pypose/pypose). SE(3) / SO(3) Lie-group optimisation.
- [Open3D](http://www.open3d.org/). Classical point-cloud ops + visualisation.
- [PCL (Point Cloud Library)](https://pointclouds.org/). C++ classical 3D reference.
- [PyTorch3D](https://github.com/facebookresearch/pytorch3d). Differentiable rendering + mesh / point ops.
- [`pyceres`](https://github.com/cvg/pyceres). Ceres with Python bindings.
- [`pycolmap`](https://github.com/colmap/pycolmap). COLMAP's Python bindings.
- [`evo`](https://github.com/MichaelGrupp/evo). Trajectory evaluation (ATE / RPE).

## Features + matching

- Lowe, D. ["Distinctive Image Features from Scale-Invariant Keypoints"](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf), IJCV 2004. SIFT.
- Rublee, E. et al. ["ORB: An efficient alternative to SIFT or SURF"](https://ieeexplore.ieee.org/document/6126544), ICCV 2011.
- DeTone, D., Malisiewicz, T., Rabinovich, A. ["SuperPoint: Self-Supervised Interest Point Detection and Description"](https://arxiv.org/abs/1712.07629), CVPR Workshop 2018.
- Tyszkiewicz, M. et al. ["DISK: Learning local features with policy gradient"](https://arxiv.org/abs/2006.13566), NeurIPS 2020.
- Zhao, X. et al. ["ALIKED: A Lighter Keypoint and Descriptor Extraction Network via Deformable Transformation"](https://arxiv.org/abs/2304.03608), 2023.
- Potje, G. et al. ["XFeat: Accelerated Features for Lightweight Image Matching"](https://arxiv.org/abs/2404.19174), CVPR 2024.
- Sarlin, P.-E. et al. ["SuperGlue: Learning Feature Matching with Graph Neural Networks"](https://arxiv.org/abs/1911.11763), CVPR 2020.
- Lindenberger, P., Sarlin, P.-E., Pollefeys, M. ["LightGlue: Local Feature Matching at Light Speed"](https://arxiv.org/abs/2306.13643), ICCV 2023.
- Sun, J. et al. ["LoFTR: Detector-Free Local Feature Matching with Transformers"](https://arxiv.org/abs/2104.00680), CVPR 2021.

## Optical flow

- Dosovitskiy, A. et al. ["FlowNet: Learning Optical Flow with Convolutional Networks"](https://arxiv.org/abs/1504.06852), ICCV 2015.
- Sun, D. et al. ["PWC-Net: CNNs for Optical Flow Using Pyramid, Warping, and Cost Volume"](https://arxiv.org/abs/1709.02371), CVPR 2018.
- Teed, Z. & Deng, J. ["RAFT: Recurrent All-Pairs Field Transforms for Optical Flow"](https://arxiv.org/abs/2003.12039), ECCV 2020. Reference code: [`princeton-vl/RAFT`](https://github.com/princeton-vl/RAFT).
- Jiang, S. et al. ["Learning to Estimate Hidden Motions with Global Motion Aggregation"](https://arxiv.org/abs/2104.02409), ICCV 2021. GMA.
- Xu, H. et al. ["GMFlow: Learning Optical Flow via Global Matching"](https://arxiv.org/abs/2111.13680), CVPR 2022.
- Xu, H. et al. ["Unifying Flow, Stereo and Depth Estimation"](https://arxiv.org/abs/2211.05783), TPAMI 2023. Unimatch.
- Huang, Z. et al. ["FlowFormer: A Transformer Architecture for Optical Flow"](https://arxiv.org/abs/2203.16194), ECCV 2022.
- Wang, Y. et al. ["SEA-RAFT: Simple, Efficient, Accurate RAFT for Optical Flow"](https://arxiv.org/abs/2405.14793), ECCV 2024.
- Zhang, Z. et al. ["NeuFlow v2"](https://arxiv.org/abs/2408.10161), 2024. Real-time edge flow.
- Doersch, C. et al. ["TAPIR: Tracking Any Point with per-frame Initialization and temporal Refinement"](https://arxiv.org/abs/2306.08637), ICCV 2023. Point-tracking adjacent primitive.
- Karaev, N. et al. ["CoTracker: It is Better to Track Together"](https://arxiv.org/abs/2307.07635), ECCV 2024.

### Benchmarks

- [MPI Sintel](http://sintel.is.tue.mpg.de/).
- [KITTI stereo + flow](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php).
- [Spring benchmark](https://spring-benchmark.org/).
- [Middlebury](https://vision.middlebury.edu/flow/).

## Depth estimation

### Monocular

- Ranftl, R. et al. ["Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-shot Cross-dataset Transfer"](https://arxiv.org/abs/1907.01341), TPAMI 2020. MiDaS.
- Bhat, S. F., Birkl, R., Wofk, D., Wonka, P. ["ZoeDepth: Zero-shot Transfer by Combining Relative and Metric Depth"](https://arxiv.org/abs/2302.12288), 2023.
- Yang, L. et al. ["Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data"](https://arxiv.org/abs/2401.10891), CVPR 2024.
- Yang, L. et al. ["Depth Anything V2"](https://arxiv.org/abs/2406.09414), 2024.
- Piccinelli, L. et al. ["UniDepth: Universal Monocular Metric Depth Estimation"](https://arxiv.org/abs/2403.18913), CVPR 2024.
- Yin, W. et al. ["Metric3D: Towards Zero-shot Metric 3D Prediction from A Single Image"](https://arxiv.org/abs/2307.10984), ICCV 2023.
- Ke, B. et al. ["Repurposing Diffusion-Based Image Generators for Monocular Depth Estimation"](https://arxiv.org/abs/2312.02145), CVPR 2024. Marigold.
- Godard, C. et al. ["Digging Into Self-Supervised Monocular Depth Estimation"](https://arxiv.org/abs/1806.01260), ICCV 2019. Monodepth2.
- Watson, J. et al. ["The Temporal Opportunist: Self-Supervised Multi-Frame Monocular Depth"](https://arxiv.org/abs/2104.14540), CVPR 2021. ManyDepth.

### Stereo

- Hirschmüller, H. ["Stereo Processing by Semiglobal Matching and Mutual Information"](https://elib.dlr.de/51946/1/180Hirschmueller.pdf), IEEE PAMI 2008. SGM.
- Lipson, L., Teed, Z., Deng, J. ["RAFT-Stereo: Multilevel Recurrent Field Transforms for Stereo Matching"](https://arxiv.org/abs/2109.07547), 3DV 2021.
- Xu, G. et al. ["Iterative Geometry Encoding Volume for Stereo Matching"](https://arxiv.org/abs/2303.06615), CVPR 2023. IGEV.
- Wang, X. et al. ["Selective-IGEV: Selective Stereo Matching"](https://arxiv.org/abs/2403.00486), CVPR 2024.
- Weinzaepfel, P. et al. ["CroCo v2: Improved Cross-view Completion Pre-training for Stereo and Flow"](https://arxiv.org/abs/2211.10408), ICCV 2023.
- Wen, C. et al. ["FoundationStereo"](https://arxiv.org/abs/2501.09898), CVPR 2025.

### Multi-view stereo

- Yao, Y. et al. ["MVSNet: Depth Inference for Unstructured Multi-view Stereo"](https://arxiv.org/abs/1804.02505), ECCV 2018.
- Gu, X. et al. ["Cascade Cost Volume for High-Resolution Multi-View Stereo"](https://arxiv.org/abs/1912.06378), CVPR 2020.
- Schönberger, J. et al. ["Pixelwise View Selection for Unstructured Multi-View Stereo"](https://arxiv.org/abs/1607.00949), ECCV 2016. COLMAP MVS.
- Wang, S. et al. ["DUSt3R: Geometric 3D Vision Made Easy"](https://arxiv.org/abs/2312.14132), CVPR 2024.
- Leroy, V. et al. ["Grounding Image Matching in 3D with MASt3R"](https://arxiv.org/abs/2406.09756), ECCV 2024.
- Duisterhof, B. et al. ["MASt3R-SfM: a Fully-Integrated Solution for Unconstrained Structure-from-Motion"](https://arxiv.org/abs/2409.19152), 2024.

### Benchmarks

- [NYUv2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html). Indoor monocular depth.
- [KITTI depth benchmark](https://www.cvlibs.net/datasets/kitti/eval_depth.php).
- [Middlebury Stereo 2014](https://vision.middlebury.edu/stereo/data/scenes2014/).
- [ETH3D benchmarks](https://www.eth3d.net/).
- [DTU MVS dataset](https://roboimagedata.compute.dtu.dk/).
- [Tanks and Temples](https://www.tanksandtemples.org/).
- [ScanNet / ScanNet v2 / ScanNet++](https://www.scan-net.org/).
- [Sintel depth](http://sintel.is.tue.mpg.de/depth).

## Structure-from-motion (SfM)

- Schönberger, J. & Frahm, J.-M. ["Structure-from-Motion Revisited"](https://arxiv.org/abs/1604.04143), CVPR 2016. COLMAP.
- Schönberger, J. et al. ["From Single Image Query to Detailed 3D Reconstruction"](https://openaccess.thecvf.com/content_cvpr_2015/papers/Schonberger_From_Single_Image_2015_CVPR_paper.pdf), CVPR 2015.
- Sarlin, P.-E., Cadena, C., Siegwart, R., Dymczyk, M. ["From Coarse to Fine: Robust Hierarchical Localization at Large Scale"](https://arxiv.org/abs/1812.03506), CVPR 2019. hloc.
- Lindenberger, P. et al. ["Pixel-Perfect Structure-from-Motion with Featuremetric Refinement"](https://arxiv.org/abs/2108.08291), ICCV 2021.
- Pan, L. et al. ["GLOMAP: A General Global Structure-from-Motion Pipeline"](https://arxiv.org/abs/2407.20219), ECCV 2024.

Reference codebases:

- [`colmap/colmap`](https://github.com/colmap/colmap) + [docs](https://colmap.github.io/).
- [`cvg/Hierarchical-Localization`](https://github.com/cvg/Hierarchical-Localization) (hloc).
- [`cvg/pixel-perfect-sfm`](https://github.com/cvg/pixel-perfect-sfm).
- [`colmap/glomap`](https://github.com/colmap/glomap).
- [OpenMVG](https://github.com/openMVG/openMVG), [OpenMVS](https://github.com/cdcseacave/openMVS).

## Visual-inertial SLAM

- Mur-Artal, R. et al. ["ORB-SLAM: A Versatile and Accurate Monocular SLAM System"](https://arxiv.org/abs/1502.00956), IEEE T-RO 2015.
- Mur-Artal, R., Tardós, J. D. ["ORB-SLAM2"](https://arxiv.org/abs/1610.06475), IEEE T-RO 2017.
- Campos, C. et al. ["ORB-SLAM3: An Accurate Open-Source Library for Visual, Visual-Inertial, and Multimap SLAM"](https://arxiv.org/abs/2007.11898), IEEE T-RO 2021.
- Qin, T., Li, P., Shen, S. ["VINS-Mono: A Robust and Versatile Monocular Visual-Inertial State Estimator"](https://arxiv.org/abs/1708.03852), IEEE T-RO 2018.
- Geneva, P. et al. ["OpenVINS: A Research Platform for Visual-Inertial Estimation"](https://arxiv.org/abs/1904.03796), ICRA 2020.
- Usenko, V. et al. ["Visual-Inertial Mapping with Non-Linear Factor Recovery"](https://arxiv.org/abs/1907.04523), IEEE T-RO 2020. Basalt.
- Rosinol, A. et al. ["Kimera: an Open-Source Library for Real-Time Metric-Semantic Localization and Mapping"](https://arxiv.org/abs/1910.02490), ICRA 2020.
- Teed, Z., Deng, J. ["DROID-SLAM: Deep Visual SLAM for Monocular, Stereo, and RGB-D Cameras"](https://arxiv.org/abs/2108.10869), NeurIPS 2021.
- Lipson, L. et al. ["Deep Patch Visual SLAM"](https://arxiv.org/abs/2408.17059), ECCV 2024. DPV-SLAM.
- Czarnowski, J. et al. ["DeepFactors"](https://arxiv.org/abs/2001.05049), RA-L 2020.
- Mourikis, A., Roumeliotis, S. ["A Multi-State Constraint Kalman Filter for Vision-aided Inertial Navigation"](https://doi.org/10.1109/ROBOT.2007.364024), ICRA 2007. MSCKF.
- Shan, T. et al. ["LIO-SAM: Tightly-coupled LiDAR Inertial Odometry via Smoothing and Mapping"](https://arxiv.org/abs/2007.00258), IROS 2020.
- Xu, W. et al. ["FAST-LIO2: Fast Direct LiDAR-inertial Odometry"](https://arxiv.org/abs/2107.06829), IEEE T-RO 2022.
- Shan, T. et al. ["LVI-SAM: Tightly-coupled Lidar-Visual-Inertial Odometry"](https://arxiv.org/abs/2104.10831), ICRA 2021.

Reference codebases:

- [`UZ-SLAMLab/ORB_SLAM3`](https://github.com/UZ-SLAMLab/ORB_SLAM3).
- [`HKUST-Aerial-Robotics/VINS-Fusion`](https://github.com/HKUST-Aerial-Robotics/VINS-Fusion).
- [`rpng/open_vins`](https://github.com/rpng/open_vins).
- [`VladyslavUsenko/basalt`](https://github.com/VladyslavUsenko/basalt).
- [`MIT-SPARK/Kimera-VIO`](https://github.com/MIT-SPARK/Kimera-VIO).
- [`princeton-vl/DROID-SLAM`](https://github.com/princeton-vl/DROID-SLAM).
- [`TixiaoShan/LIO-SAM`](https://github.com/TixiaoShan/LIO-SAM), [`hku-mars/FAST_LIO`](https://github.com/hku-mars/FAST_LIO).
- [`ethz-asl/kalibr`](https://github.com/ethz-asl/kalibr).

### Benchmarks

- [EuRoC MAV dataset](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets).
- [TUM VI benchmark](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset).
- [KITTI odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php).
- [Hilti SLAM challenge](https://hilti-challenge.com/).

## Point-cloud deep learning

### Point-based

- Qi, C. R. et al. ["PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation"](https://arxiv.org/abs/1612.00593), CVPR 2017.
- Qi, C. R. et al. ["PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space"](https://arxiv.org/abs/1706.02413), NeurIPS 2017.
- Qian, G. et al. ["PointNeXt: Revisiting PointNet++ with Improved Training and Scaling Strategies"](https://arxiv.org/abs/2206.04670), NeurIPS 2022.
- Zhao, H. et al. ["Point Transformer"](https://arxiv.org/abs/2012.09164), ICCV 2021.
- Wu, X. et al. ["Point Transformer V2: Grouped Vector Attention and Partition-based Pooling"](https://arxiv.org/abs/2210.05666), NeurIPS 2022.
- Wu, X. et al. ["Point Transformer V3: Simpler, Faster, Stronger"](https://arxiv.org/abs/2312.10035), CVPR 2024.
- Guo, M.-H. et al. ["PCT: Point Cloud Transformer"](https://arxiv.org/abs/2012.09688), Computational Visual Media 2021.

### Voxel / sparse-convolution

- Graham, B., Engelcke, M., van der Maaten, L. ["3D Semantic Segmentation with Submanifold Sparse Convolutional Networks"](https://arxiv.org/abs/1711.10275), CVPR 2018.
- Choy, C., Gwak, J., Savarese, S. ["4D Spatio-Temporal ConvNets: Minkowski Convolutional Neural Networks"](https://arxiv.org/abs/1904.08755), CVPR 2019.
- Tang, H. et al. ["Searching Efficient 3D Architectures with Sparse Point-Voxel Convolution"](https://arxiv.org/abs/2007.16100), ECCV 2020. SPVNAS.
- Tang, H. et al. ["TorchSparse++: Efficient Point Cloud Engine"](https://arxiv.org/abs/2310.17596), MICRO 2023.
- Zhu, X. et al. ["Cylindrical and Asymmetrical 3D Convolution Networks for LiDAR Segmentation"](https://arxiv.org/abs/2011.10033), CVPR 2021. Cylinder3D.

### Autonomy 3D detection

- Yan, Y., Mao, Y., Li, B. ["SECOND: Sparsely Embedded Convolutional Detection"](https://www.mdpi.com/1424-8220/18/10/3337), Sensors 2018.
- Lang, A. et al. ["PointPillars: Fast Encoders for Object Detection from Point Clouds"](https://arxiv.org/abs/1812.05784), CVPR 2019.
- Shi, S. et al. ["PV-RCNN"](https://arxiv.org/abs/1912.13192), CVPR 2020.
- Yin, T., Zhou, X., Krähenbühl, P. ["Center-based 3D Object Detection and Tracking"](https://arxiv.org/abs/2006.11275), CVPR 2021. CenterPoint.
- Liu, Z. et al. ["BEVFusion: Multi-Task Multi-Sensor Fusion with Unified Bird's-Eye View Representation"](https://arxiv.org/abs/2205.13542), ICRA 2023.

Reference codebases:

- [`Pointcept/Pointcept`](https://github.com/Pointcept/Pointcept). The 2024 default (PTv3 + MinkUNet + PointNeXt).
- [`NVIDIA/MinkowskiEngine`](https://github.com/NVIDIA/MinkowskiEngine).
- [`traveller59/spconv`](https://github.com/traveller59/spconv).
- [`mit-han-lab/torchsparse`](https://github.com/mit-han-lab/torchsparse).
- [`open-mmlab/mmdetection3d`](https://github.com/open-mmlab/mmdetection3d).
- [`open-mmlab/OpenPCDet`](https://github.com/open-mmlab/OpenPCDet).
- [`facebookresearch/pytorch3d`](https://github.com/facebookresearch/pytorch3d).

### Benchmarks

- [ShapeNet](https://shapenet.org/), [ModelNet40](https://modelnet.cs.princeton.edu/).
- [S3DIS](http://buildingparser.stanford.edu/dataset.html), [ScanNet](http://www.scan-net.org/), [ScanNet++](https://kaldir.vc.in.tum.de/scannetpp/).
- [SemanticKITTI](http://www.semantic-kitti.org/), [nuScenes](https://www.nuscenes.org/), [Waymo Open Dataset](https://waymo.com/open/).
- [KITTI 3D object detection](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d).

## Neural radiance fields (NeRF)

### Core papers

- Mildenhall, B. et al. ["NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis"](https://arxiv.org/abs/2003.08934), ECCV 2020 best paper.
- Müller, T. et al. ["Instant Neural Graphics Primitives with a Multiresolution Hash Encoding"](https://arxiv.org/abs/2201.05989), SIGGRAPH 2022 best paper.
- Barron, J. T. et al. ["Mip-NeRF"](https://arxiv.org/abs/2103.13415), ICCV 2021.
- Barron, J. T. et al. ["Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields"](https://arxiv.org/abs/2111.12077), CVPR 2022.
- Barron, J. T. et al. ["Zip-NeRF: Anti-Aliased Grid-Based Neural Radiance Fields"](https://arxiv.org/abs/2304.06706), ICCV 2023.
- Martin-Brualla, R. et al. ["NeRF in the Wild"](https://arxiv.org/abs/2008.02268), CVPR 2021.
- Tancik, M. et al. ["Nerfstudio: A Modular Framework for Neural Radiance Field Development"](https://arxiv.org/abs/2302.04264), SIGGRAPH 2023.

### Representation variants

- Wang, P. et al. ["NeuS: Learning Neural Implicit Surfaces by Volume Rendering for Multi-view Reconstruction"](https://arxiv.org/abs/2106.10689), NeurIPS 2021.
- Yariv, L. et al. ["Volume Rendering of Neural Implicit Surfaces"](https://arxiv.org/abs/2106.12052), NeurIPS 2021. VolSDF.
- Chen, A. et al. ["TensoRF: Tensorial Radiance Fields"](https://arxiv.org/abs/2203.09517), ECCV 2022.
- Fridovich-Keil, S. et al. ["Plenoxels"](https://arxiv.org/abs/2112.05131), CVPR 2022.
- Sun, C. et al. ["Direct Voxel Grid Optimization"](https://arxiv.org/abs/2111.11215), CVPR 2022.
- Fridovich-Keil, S. et al. ["K-Planes: Explicit Radiance Fields in Space, Time, and Appearance"](https://arxiv.org/abs/2301.10241), CVPR 2023.
- Lin, C.-H. et al. ["BARF: Bundle-Adjusting Neural Radiance Fields"](https://arxiv.org/abs/2104.06405), ICCV 2021.
- Wang, Z. et al. ["NeRF--: Neural Radiance Fields Without Known Camera Parameters"](https://arxiv.org/abs/2102.07064), 2021.
- Yu, A. et al. ["PixelNeRF: Neural Radiance Fields from One or Few Images"](https://arxiv.org/abs/2012.02190), CVPR 2021.
- Pumarola, A. et al. ["D-NeRF: Neural Radiance Fields for Dynamic Scenes"](https://arxiv.org/abs/2011.13961), CVPR 2021.
- Park, K. et al. ["HyperNeRF: A Higher-Dimensional Representation for Topologically Varying Neural Radiance Fields"](https://arxiv.org/abs/2106.13228), SIGGRAPH Asia 2021.
- Tancik, M. et al. ["Block-NeRF: Scalable Large Scene Neural View Synthesis"](https://arxiv.org/abs/2202.05263), CVPR 2022.

### Perceptual metrics

- Zhang, R. et al. ["The Unreasonable Effectiveness of Deep Features as a Perceptual Metric"](https://arxiv.org/abs/1801.03924), CVPR 2018. LPIPS.
- Wang, Z. et al. ["Image Quality Assessment: From Error Visibility to Structural Similarity"](https://doi.org/10.1109/TIP.2003.819861), IEEE TIP 2004. SSIM.

Reference codebases:

- [`nerfstudio-project/nerfstudio`](https://github.com/nerfstudio-project/nerfstudio) + [docs](https://docs.nerf.studio/).
- [`NVlabs/instant-ngp`](https://github.com/NVlabs/instant-ngp).
- [`NVlabs/tiny-cuda-nn`](https://github.com/NVlabs/tiny-cuda-nn).
- [`google-research/multinerf`](https://github.com/google-research/multinerf) — Mip-NeRF + Zip-NeRF.
- [`jonbarron/camp_zipnerf`](https://github.com/jonbarron/camp_zipnerf) — Zip-NeRF reference.
- [`Totoro97/NeuS`](https://github.com/Totoro97/NeuS), [`lioryariv/volsdf`](https://github.com/lioryariv/volsdf).

## 3D Gaussian Splatting

### Core papers

- Kerbl, B. et al. ["3D Gaussian Splatting for Real-Time Radiance Field Rendering"](https://arxiv.org/abs/2308.04079), SIGGRAPH 2023 best paper.
- Yu, Z. et al. ["Mip-Splatting: Alias-free 3D Gaussian Splatting"](https://arxiv.org/abs/2311.16493), CVPR 2024 best student paper.
- Huang, B. et al. ["2D Gaussian Splatting for Geometrically Accurate Radiance Fields"](https://arxiv.org/abs/2403.17888), SIGGRAPH 2024.
- Lu, T. et al. ["Scaffold-GS: Structured 3D Gaussians for View-Adaptive Rendering"](https://arxiv.org/abs/2312.00109), CVPR 2024.
- Kerbl, B. et al. ["A Hierarchical 3D Gaussian Representation for Real-Time Rendering of Very Large Datasets"](https://arxiv.org/abs/2406.12080), SIGGRAPH 2024.
- Guédon, A., Lepetit, V. ["SuGaR: Surface-Aligned Gaussian Splatting"](https://arxiv.org/abs/2311.12775), CVPR 2024.
- Lee, J. C. et al. ["Compact 3D Gaussian Representation for Radiance Field"](https://arxiv.org/abs/2311.13681), CVPR 2024.
- Fan, Z. et al. ["LightGaussian: Unbounded 3D Gaussian Compression"](https://arxiv.org/abs/2311.17245), NeurIPS 2024.
- Ye, V. et al. ["gsplat: An Open-Source Library for Gaussian Splatting"](https://arxiv.org/abs/2409.06765), 2024.

### Dynamic / 4D

- Wu, G. et al. ["4D Gaussian Splatting for Real-Time Dynamic Scene Rendering"](https://arxiv.org/abs/2310.08528), CVPR 2024.
- Yang, Z. et al. ["Deformable 3D Gaussians for High-Fidelity Monocular Dynamic Scene Reconstruction"](https://arxiv.org/abs/2309.13101), CVPR 2024.
- Luiten, J. et al. ["Dynamic 3D Gaussians: Tracking by Persistent Dynamic View Synthesis"](https://arxiv.org/abs/2308.09713), 3DV 2024.

### Surveys + courses

- Chen, G. et al. ["A Survey on 3D Gaussian Splatting"](https://arxiv.org/abs/2401.03890), 2024.
- [SIGGRAPH 2024 3DGS course materials](https://3dgs-course.github.io/).

Reference codebases:

- [`graphdeco-inria/gaussian-splatting`](https://github.com/graphdeco-inria/gaussian-splatting). The Inria reference.
- [`nerfstudio-project/gsplat`](https://github.com/nerfstudio-project/gsplat).
- [`pierotofy/OpenSplat`](https://github.com/pierotofy/OpenSplat).
- [`ArthurBrussee/brush`](https://github.com/ArthurBrussee/brush).
- [`spla-tam/SplaTAM`](https://github.com/spla-tam/SplaTAM).
- [`autonomousvision/mip-splatting`](https://github.com/autonomousvision/mip-splatting).
- [`hbb1/2d-gaussian-splatting`](https://github.com/hbb1/2d-gaussian-splatting).
- [`city-super/Scaffold-GS`](https://github.com/city-super/Scaffold-GS).

## Perception contract + robotics coordination

- Thrun, S., Burgard, W., Fox, D. [*Probabilistic Robotics*, MIT Press, 2005](https://mitpress.mit.edu/9780262201629/probabilistic-robotics/).
- Barfoot, T. [*State Estimation for Robotics*, Cambridge University Press, 2017](http://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser17.pdf).
- Lynch, K., Park, F. [*Modern Robotics: Mechanics, Planning, and Control*, Cambridge 2017](https://hades.mech.northwestern.edu/index.php/Modern_Robotics).
- Siciliano, B., Khatib, O. (eds.) [*Springer Handbook of Robotics*, 2nd ed., 2016](https://link.springer.com/referencework/10.1007/978-3-319-32552-1).
- Sola, J. ["Quaternion kinematics for the error-state Kalman filter"](https://arxiv.org/abs/1711.02508), 2017.
- Kaess, M. et al. ["iSAM2: Incremental Smoothing and Mapping Using the Bayes Tree"](https://www.cs.cmu.edu/~kaess/pub/Kaess12ijrr.pdf), IJRR 2012.
- Dellaert, F., Kaess, M. ["Factor Graphs for Robot Perception"](https://www.cs.cmu.edu/~kaess/pub/Dellaert17fnt.pdf), Foundations and Trends in Robotics 2017.
- [ROS 2 REP 103 — coordinate frame conventions](https://www.ros.org/reps/rep-0103.html).
- [ROS 2 REP 105 — coordinate frames for mobile platforms](https://www.ros.org/reps/rep-0105.html).

### Reference autonomy stacks

- [Autoware](https://autoware.org/).
- [ApolloAuto](https://github.com/ApolloAuto/apollo).
- [Nav2](https://docs.nav2.org/).
- [MoveIt](https://moveit.ros.org/).

## Sim-to-real + synthetic data from NeRF / 3DGS

- Yang, Z. et al. ["UniSim: A Neural Closed-Loop Sensor Simulator"](https://arxiv.org/abs/2308.01898), CVPR 2023.
- [NVIDIA Omniverse + Replicator](https://developer.nvidia.com/omniverse/replicator).
- [CARLA](https://carla.org/), [AirSim](https://microsoft.github.io/AirSim/).

## Tooling for inspection + evaluation

- [`MichaelGrupp/evo`](https://github.com/MichaelGrupp/evo). Trajectory evaluation.
- [`cnr-isti-vclab/meshlab`](https://www.meshlab.net/). Mesh inspection.
- [`CloudCompare`](https://www.danielgm.net/cc/). Point-cloud inspection.
- [FiftyOne (Voxel51)](https://docs.voxel51.com/). Dataset / prediction inspection.
- [Rerun](https://rerun.io/). Multi-modal (point cloud + image + pose) time-series visualisation; the modern alternative to RViz for research work.

## Conference proceedings + research blogs

- [CVF Open Access](https://openaccess.thecvf.com/), [NeurIPS Proceedings](https://papers.neurips.cc/), [ICLR via OpenReview](https://openreview.net/group?id=ICLR.cc).
- [SIGGRAPH / SIGGRAPH Asia](https://www.siggraph.org/).
- [RSS](https://roboticsconference.org/), [ICRA](https://www.icra2024.org/), [IROS](https://iros2024-abudhabi.org/).
- [Meta FAIR](https://ai.meta.com/research/) — DUSt3R, MASt3R.
- [NVIDIA Research](https://research.nvidia.com/) — Instant-NGP.
- [Google Scholar + Papers With Code topic pages](https://paperswithcode.com/task/novel-view-synthesis).
- [GraphDECO (Inria)](https://team.inria.fr/graphdeco/) — 3D Gaussian Splatting origin lab.
- [ETHZ CVG](https://cvg.ethz.ch/) — hloc, PixelPerfect-SfM, Basalt.
- [UZ-SLAMLab (Zaragoza)](https://webdiis.unizar.es/~slaml/) — ORB-SLAM3.
