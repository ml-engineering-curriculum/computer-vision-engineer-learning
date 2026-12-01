# Resources — mod-103

Curated references for detection, segmentation, multi-object tracking, open-vocabulary extensions, and the production frameworks + benchmarks that ship this module's work.

## Detector families

### One-stage

- Redmon, J. & Farhadi, A. ["YOLOv3: An Incremental Improvement"](https://arxiv.org/abs/1804.02767), 2018. Historical baseline.
- Lin, T.-Y. et al. ["Focal Loss for Dense Object Detection"](https://arxiv.org/abs/1708.02002), ICCV 2017. RetinaNet + focal loss.
- Tian, Z. et al. ["FCOS: Fully Convolutional One-Stage Object Detection"](https://arxiv.org/abs/1904.01355), ICCV 2019. Anchor-free one-stage reference.
- Ge, Z. et al. ["YOLOX: Exceeding YOLO Series in 2021"](https://arxiv.org/abs/2107.08430), 2021. Anchor-free YOLO; Apache-2.0.
- Wang, C.-Y., Bochkovskiy, A., Liao, H.-Y. M. ["YOLOv7: Trainable bag-of-freebies"](https://arxiv.org/abs/2207.02696), CVPR 2023.
- Jocher, G. et al. ["Ultralytics YOLOv8 Docs"](https://docs.ultralytics.com/models/yolov8/), 2023.
- Wang, C.-Y. et al. ["YOLOv9: Learning What You Want to Learn Using Programmable Gradient Information"](https://arxiv.org/abs/2402.13616), 2024.
- Wang, A. et al. ["YOLOv10: Real-Time End-to-End Object Detection"](https://arxiv.org/abs/2405.14458), 2024.
- Ultralytics. ["YOLO11 Docs"](https://docs.ultralytics.com/models/yolo11/), 2024.

### Two-stage

- Girshick, R. ["Fast R-CNN"](https://arxiv.org/abs/1504.08083), ICCV 2015.
- Ren, S. et al. ["Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks"](https://arxiv.org/abs/1506.01497), NeurIPS 2015.
- Lin, T.-Y. et al. ["Feature Pyramid Networks for Object Detection"](https://arxiv.org/abs/1612.03144), CVPR 2017. FPN.
- Cai, Z. & Vasconcelos, N. ["Cascade R-CNN: Delving into High Quality Object Detection"](https://arxiv.org/abs/1712.00726), CVPR 2018.

### Set-prediction (DETR family)

- Carion, N. et al. ["End-to-End Object Detection with Transformers"](https://arxiv.org/abs/2005.12872), ECCV 2020. DETR.
- Zhu, X. et al. ["Deformable DETR"](https://arxiv.org/abs/2010.04159), ICLR 2021.
- Liu, S. et al. ["DAB-DETR: Dynamic Anchor Boxes Are Better Queries for DETR"](https://arxiv.org/abs/2201.12329), ICLR 2022.
- Li, F. et al. ["DN-DETR: Accelerate DETR Training by Introducing Query DeNoising"](https://arxiv.org/abs/2203.01305), CVPR 2022.
- Zhang, H. et al. ["DINO: DETR with Improved DeNoising Anchor Boxes for End-to-End Object Detection"](https://arxiv.org/abs/2203.03605), ICLR 2023.
- Zong, Z., Song, G., Liu, Y. ["Co-DETR: DETR with Collaborative Hybrid Assignments Training"](https://arxiv.org/abs/2211.12860), ICCV 2023.
- Lv, W. et al. ["RT-DETR: DETRs Beat YOLOs on Real-time Object Detection"](https://arxiv.org/abs/2304.08069), CVPR 2024.

## Segmentation

### Semantic

- Long, J., Shelhamer, E., Darrell, T. ["Fully Convolutional Networks for Semantic Segmentation"](https://arxiv.org/abs/1411.4038), CVPR 2015.
- Ronneberger, O., Fischer, P., Brox, T. ["U-Net: Convolutional Networks for Biomedical Image Segmentation"](https://arxiv.org/abs/1505.04597), MICCAI 2015.
- Chen, L.-C. et al. ["Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation"](https://arxiv.org/abs/1802.02611), ECCV 2018. DeepLabV3+.
- Xiao, T. et al. ["Unified Perceptual Parsing for Scene Understanding"](https://arxiv.org/abs/1807.10221), ECCV 2018. UperNet.
- Zheng, S. et al. ["Rethinking Semantic Segmentation from a Sequence-to-Sequence Perspective with Transformers"](https://arxiv.org/abs/2012.15840), CVPR 2021. SETR.
- Strudel, R. et al. ["Segmenter: Transformer for Semantic Segmentation"](https://arxiv.org/abs/2105.05633), ICCV 2021.
- Xie, E. et al. ["SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers"](https://arxiv.org/abs/2105.15203), NeurIPS 2021.
- Guo, M.-H. et al. ["SegNeXt: Rethinking Convolutional Attention Design for Semantic Segmentation"](https://arxiv.org/abs/2209.08575), NeurIPS 2022.

### Instance

- He, K. et al. ["Mask R-CNN"](https://arxiv.org/abs/1703.06870), ICCV 2017.
- Bolya, D. et al. ["YOLACT: Real-time Instance Segmentation"](https://arxiv.org/abs/1904.02689), ICCV 2019.
- Wang, X. et al. ["SOLOv2: Dynamic and Fast Instance Segmentation"](https://arxiv.org/abs/2003.10152), NeurIPS 2020.
- Ultralytics. ["YOLOv8 / YOLOv11 Segmentation Docs"](https://docs.ultralytics.com/tasks/segment/).

### Panoptic + universal

- Kirillov, A. et al. ["Panoptic Segmentation"](https://arxiv.org/abs/1801.00868), CVPR 2019.
- Kirillov, A. et al. ["Panoptic Feature Pyramid Networks"](https://arxiv.org/abs/1901.02446), CVPR 2019.
- Cheng, B., Schwing, A. G., Kirillov, A. ["Per-Pixel Classification is Not All You Need for Semantic Segmentation"](https://arxiv.org/abs/2107.06278), NeurIPS 2021. MaskFormer.
- Cheng, B. et al. ["Masked-attention Mask Transformer for Universal Image Segmentation"](https://arxiv.org/abs/2112.01527), CVPR 2022. Mask2Former.
- Jain, J. et al. ["OneFormer: One Transformer to Rule Universal Image Segmentation"](https://arxiv.org/abs/2211.06220), CVPR 2023.
- Cheng, H. K. et al. ["kMaX-DeepLab: k-means Mask Transformer"](https://arxiv.org/abs/2207.04044), ECCV 2022.
- Cheng, B. et al. ["Boundary IoU"](https://arxiv.org/abs/2103.16562), CVPR 2021. Boundary-focused seg metric.

### Promptable segmentation — SAM and SAM 2

- Kirillov, A. et al. ["Segment Anything"](https://arxiv.org/abs/2304.02643), ICCV 2023. SAM + SA-1B.
- Ravi, N. et al. ["SAM 2: Segment Anything in Images and Videos"](https://arxiv.org/abs/2408.00714), ICLR 2025.
- Zhang, C. et al. ["MobileSAM"](https://arxiv.org/abs/2306.14289), 2023.
- Zhao, X. et al. ["FastSAM"](https://arxiv.org/abs/2306.12156), 2023.
- Xiong, Y. et al. ["EfficientSAM"](https://arxiv.org/abs/2312.00863), CVPR 2024.
- [`facebookresearch/segment-anything`](https://github.com/facebookresearch/segment-anything) and [`facebookresearch/sam2`](https://github.com/facebookresearch/sam2) reference code.

## Multi-object tracking

### SORT family

- Bewley, A. et al. ["Simple Online and Realtime Tracking"](https://arxiv.org/abs/1602.00763), ICIP 2016. SORT.
- Wojke, N., Bewley, A., Paulus, D. ["Simple Online and Realtime Tracking with a Deep Association Metric"](https://arxiv.org/abs/1703.07402), ICIP 2017. DeepSORT.
- Zhang, Y. et al. ["ByteTrack: Multi-Object Tracking by Associating Every Detection Box"](https://arxiv.org/abs/2110.06864), ECCV 2022.
- Cao, J. et al. ["Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking"](https://arxiv.org/abs/2203.14360), CVPR 2023.
- Du, Y. et al. ["StrongSORT: Make DeepSORT Great Again"](https://arxiv.org/abs/2202.13514), 2022.
- Aharon, N., Orfaig, R., Bobrovsky, B.-Z. ["BoT-SORT: Robust Associations Multi-Pedestrian Tracking"](https://arxiv.org/abs/2206.14651), 2022.

### End-to-end trackers

- Meinhardt, T. et al. ["TrackFormer: Multi-Object Tracking with Transformers"](https://arxiv.org/abs/2101.02702), CVPR 2022.
- Zeng, F. et al. ["MOTR: End-to-End Multiple-Object Tracking with Transformer"](https://arxiv.org/abs/2105.03247), ECCV 2022.
- Zhang, Y. et al. ["MOTRv2: Bootstrapping End-to-End Multi-Object Tracking by Pretrained Object Detectors"](https://arxiv.org/abs/2211.09791), CVPR 2023.
- Gao, R. et al. ["MeMOTR: Long-Term Memory-Augmented Transformer for Multi-Object Tracking"](https://arxiv.org/abs/2307.15700), ICCV 2023.

### Metrics

- Bernardin, K. & Stiefelhagen, R. ["Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics"](https://doi.org/10.1155/2008/246309), EURASIP 2008. MOTA.
- Ristani, E. et al. ["Performance Measures and a Data Set for Multi-Target, Multi-Camera Tracking"](https://arxiv.org/abs/1609.01775), ECCV 2016. IDF1.
- Luiten, J. et al. ["HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking"](https://arxiv.org/abs/2009.07736), IJCV 2021.

## Open-vocabulary detection and segmentation

### Detection

- Zareian, A. et al. ["Open-Vocabulary Object Detection Using Captions"](https://arxiv.org/abs/2011.10678), CVPR 2021. OVR-CNN.
- Gu, X. et al. ["Open-Vocabulary Object Detection via Vision and Language Knowledge Distillation"](https://arxiv.org/abs/2104.13921), ICLR 2022. ViLD.
- Minderer, M. et al. ["Simple Open-Vocabulary Object Detection with Vision Transformers"](https://arxiv.org/abs/2205.06230), ECCV 2022. OWL-ViT.
- Minderer, M. et al. ["Scaling Open-Vocabulary Object Detection"](https://arxiv.org/abs/2306.09683), NeurIPS 2023. OWLv2.
- Liu, S. et al. ["Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection"](https://arxiv.org/abs/2303.05499), ECCV 2024.
- Ren, T. et al. ["Grounding DINO 1.5: Advance the 'Edge' of Open-Set Object Detection"](https://arxiv.org/abs/2405.10300), 2024.
- Cheng, T. et al. ["YOLO-World: Real-Time Open-Vocabulary Object Detection"](https://arxiv.org/abs/2401.17270), CVPR 2024.
- Li, L. H. et al. ["Grounded Language-Image Pre-training"](https://arxiv.org/abs/2112.03857), CVPR 2022. GLIP.
- Shen, Y. et al. ["APE: Aligning and Prompting Everything All at Once for Universal Visual Perception"](https://arxiv.org/abs/2312.02153), CVPR 2024.

### Open-vocab segmentation

- Ghiasi, G. et al. ["Scaling Open-Vocabulary Image Segmentation with Image-Level Labels"](https://arxiv.org/abs/2112.12143), ECCV 2022. OpenSeg.
- Xu, J. et al. ["Open-Vocabulary Panoptic Segmentation with Text-to-Image Diffusion Models"](https://arxiv.org/abs/2303.04803), CVPR 2023. ODISE.
- Yu, Q. et al. ["Convolutions Die Hard: Open-Vocabulary Segmentation with Single Frozen Convolutional CLIP"](https://arxiv.org/abs/2308.02487), NeurIPS 2023. FC-CLIP.
- Cho, S. et al. ["CAT-Seg: Cost Aggregation for Open-Vocabulary Semantic Segmentation"](https://arxiv.org/abs/2303.11797), CVPR 2024.
- Ren, T. et al. ["Grounded-SAM: Assembling Open-World Models for Diverse Visual Tasks"](https://arxiv.org/abs/2401.14159), 2024.
- [`IDEA-Research/Grounded-Segment-Anything`](https://github.com/IDEA-Research/Grounded-Segment-Anything).
- [`IDEA-Research/Grounded-SAM-2`](https://github.com/IDEA-Research/Grounded-SAM-2).

## Shipping frameworks

- [Detectron2](https://github.com/facebookresearch/detectron2) — Meta FAIR's reference detection + segmentation codebase. [Docs](https://detectron2.readthedocs.io/).
- [MMDetection](https://github.com/open-mmlab/mmdetection) — OpenMMLab detection codebase.
- [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) — OpenMMLab segmentation codebase.
- [MMTracking](https://github.com/open-mmlab/mmtracking) — OpenMMLab tracking codebase (MOT, SOT, VIS, VOS).
- [MMDeploy](https://github.com/open-mmlab/mmdeploy) — OpenMMLab export + deployment tooling.
- [Ultralytics](https://github.com/ultralytics/ultralytics) — YOLOv8 / v10 / v11 / RT-DETR / SAM / tracking. [Docs](https://docs.ultralytics.com/).
- [Hugging Face Transformers vision tasks](https://huggingface.co/docs/transformers/tasks/object_detection) — unified inference API for detection + segmentation.
- [`detrex`](https://github.com/IDEA-Research/detrex) — reference codebase for DETR-family detectors built on Detectron2.
- [`facebookresearch/Mask2Former`](https://github.com/facebookresearch/Mask2Former) — Mask2Former reference code.
- [Supervision](https://github.com/roboflow/supervision) — composable Python annotator + tracker + counter stack.
- [`abewley/sort`](https://github.com/abewley/sort), [`ifzhang/ByteTrack`](https://github.com/ifzhang/ByteTrack), [`noahcao/OC_SORT`](https://github.com/noahcao/OC_SORT), [`NirAharon/BoT-SORT`](https://github.com/NirAharon/BoT-SORT), [`megvii-research/MOTRv2`](https://github.com/megvii-research/MOTRv2) — tracker reference codebases.

## Benchmarks + standards

### Detection + instance segmentation

- Lin, T.-Y. et al. ["Microsoft COCO: Common Objects in Context"](https://arxiv.org/abs/1405.0312), ECCV 2014. [COCO dataset site](https://cocodataset.org/). [`cocoapi` on GitHub](https://github.com/cocodataset/cocoapi).
- Gupta, A., Dollár, P., Girshick, R. ["LVIS: A Dataset for Large Vocabulary Instance Segmentation"](https://arxiv.org/abs/1908.03195), CVPR 2019. [LVIS dataset site](https://www.lvisdataset.org/). [`lvis-api`](https://github.com/lvis-dataset/lvis-api).
- Kuznetsova, A. et al. ["The Open Images Dataset V4"](https://arxiv.org/abs/1811.00982), IJCV 2020. [Open Images V7](https://storage.googleapis.com/openimages/web/index.html).
- Shao, S. et al. ["Objects365: A Large-scale, High-quality Dataset for Object Detection"](https://openaccess.thecvf.com/content_ICCV_2019/papers/Shao_Objects365_A_Large-Scale_High-Quality_Dataset_for_Object_Detection_ICCV_2019_paper.pdf), ICCV 2019. [O365](https://www.objects365.org/).

### Segmentation

- Zhou, B. et al. ["Scene Parsing through ADE20K Dataset"](https://arxiv.org/abs/1608.05442), CVPR 2017. [ADE20K dataset site](https://groups.csail.mit.edu/vision/datasets/ADE20K/).
- Cordts, M. et al. ["The Cityscapes Dataset for Semantic Urban Scene Understanding"](https://arxiv.org/abs/1604.01685), CVPR 2016. [Cityscapes site](https://www.cityscapes-dataset.com/).
- [COCO Panoptic](https://cocodataset.org/#panoptic-2020), [`panopticapi`](https://github.com/cocodataset/panopticapi).
- Perazzi, F. et al. ["A Benchmark Dataset and Evaluation Methodology for Video Object Segmentation"](https://arxiv.org/abs/1704.00675), CVPR 2016. [DAVIS](https://davischallenge.org/).

### Tracking

- Leal-Taixé, L. et al. ["MOTChallenge 2015"](https://arxiv.org/abs/1504.01942) / MOT17 / MOT20 on [MOTChallenge](https://motchallenge.net/).
- Sun, P. et al. ["DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion"](https://arxiv.org/abs/2111.14690), CVPR 2022. [DanceTrack GitHub](https://github.com/DanceTrack/DanceTrack).
- Yu, F. et al. ["BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning"](https://arxiv.org/abs/1805.04687), CVPR 2020. [BDD100K](https://bdd-data.berkeley.edu/).
- Dave, A. et al. ["TAO: A Large-scale Benchmark for Tracking Any Object"](https://arxiv.org/abs/2005.10356), ECCV 2020.
- Cui, Y. et al. ["SportsMOT: A Large Multi-Object Tracking Dataset in Multiple Sports Scenes"](https://arxiv.org/abs/2304.05170), 2023.
- [`JonathonLuiten/TrackEval`](https://github.com/JonathonLuiten/TrackEval) — HOTA / MOTA / IDF1 evaluator.

### Robustness + domain-shift references (mod-108 hand-off)

- Hendrycks, D. & Dietterich, T. ["Benchmarking Neural Network Robustness to Common Corruptions and Perturbations"](https://arxiv.org/abs/1903.12261), ICLR 2019. ImageNet-C.
- Michaelis, C. et al. ["Benchmarking Robustness in Object Detection: Autonomous Driving when Winter is Coming"](https://arxiv.org/abs/1907.07484), 2019. Robust-COCO.

## Tooling for evaluation + dataset inspection

- [`pycocotools`](https://github.com/cocodataset/cocoapi) — COCO AP evaluator.
- [`panopticapi`](https://github.com/cocodataset/panopticapi) — PQ evaluator.
- [`lvis-api`](https://github.com/lvis-dataset/lvis-api) — LVIS evaluator.
- [`JonathonLuiten/TrackEval`](https://github.com/JonathonLuiten/TrackEval) — MOT evaluator.
- [FiftyOne (Voxel51)](https://docs.voxel51.com/) — dataset + prediction inspection; per-slice reports.
- [Roboflow + Supervision](https://github.com/roboflow/supervision) — annotation + tracker + counter utilities.
- [CVAT](https://www.cvat.ai/), [Label Studio](https://labelstud.io/) — annotation tools; both ship SAM / Grounded-SAM integrations.

## Vendor model zoos + on-device references

- [NVIDIA NGC catalogue](https://catalog.ngc.nvidia.com/) — Jetson / cloud detection + segmentation models.
- [NVIDIA TAO Toolkit](https://developer.nvidia.com/tao-toolkit) — vendor training + export path for DetectNet, Mask R-CNN, DINO.
- [Qualcomm AI Hub](https://aihub.qualcomm.com/) — on-device latency + accuracy on Snapdragon NPUs for YOLO, detection, segmentation.
- [Apple Core ML Models](https://developer.apple.com/machine-learning/models/) — Core ML–exported detection / segmentation references.
- [Intel OpenVINO Model Zoo](https://github.com/openvinotoolkit/open_model_zoo) — Intel inference references.
- [LiteRT examples](https://ai.google.dev/edge/litert) — Android / cross-mobile detection + segmentation examples.
- [Hugging Face Hub — object detection](https://huggingface.co/models?pipeline_tag=object-detection), [image segmentation](https://huggingface.co/models?pipeline_tag=image-segmentation).

## Related conference proceedings + lab blogs

- [CVF Open Access](https://openaccess.thecvf.com/), [NeurIPS Proceedings](https://papers.neurips.cc/), [ICLR via OpenReview](https://openreview.net/group?id=ICLR.cc).
- [Meta FAIR research](https://ai.meta.com/research/) — SAM / SAM 2 / Mask2Former / DETR.
- [IDEA Research](https://github.com/IDEA-Research) — DINO-DETR / Grounding DINO / Grounded-SAM.
- [OpenMMLab](https://github.com/open-mmlab) — MMDetection / MMSegmentation / MMTracking.
- [Ultralytics blog](https://www.ultralytics.com/blog) — YOLOvN release notes.
- [Papers With Code — Object Detection](https://paperswithcode.com/task/object-detection), [Instance Segmentation](https://paperswithcode.com/task/instance-segmentation), [Panoptic Segmentation](https://paperswithcode.com/task/panoptic-segmentation), [Multi-Object Tracking](https://paperswithcode.com/task/multi-object-tracking).
