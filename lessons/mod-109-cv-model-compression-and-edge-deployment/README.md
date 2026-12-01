# mod-109-cv-model-compression-and-edge-deployment: Model Compression and Edge Deployment for CV

**Estimated effort:** 18 hours.

## Learning objectives

- Ship post-training quantization — FP16 / BF16, int8 (dynamic / static / QAT where needed), int4 (GPTQ / AWQ / SmoothQuant for VLMs); defend accuracy / latency / memory trade-offs with [`torchao`](https://github.com/pytorch/ao), [Intel NNCF](https://github.com/openvinotoolkit/nncf), and [TensorRT quantization toolkits](https://docs.nvidia.com/deeplearning/tensorrt/latest/).
- Ship structured and unstructured pruning; ship distillation — [MobileSAM](https://arxiv.org/abs/2306.14289) / [FastSAM](https://arxiv.org/abs/2306.12156)-style for segmentation, [DeiT](https://arxiv.org/abs/2012.12877) distillation-token style for classification, and few-step diffusion distillation ([LCM](https://arxiv.org/abs/2310.04378) + [LCM-LoRA](https://arxiv.org/abs/2311.05556)) for generation.
- Ship [ONNX](https://onnx.ai/) export + [ONNX Runtime](https://onnxruntime.ai/) for cross-platform baseline; ship [TensorRT](https://developer.nvidia.com/tensorrt) + [Triton Inference Server](https://github.com/triton-inference-server/server) + [Torch-TensorRT](https://pytorch.org/TensorRT/) for NVIDIA cloud + edge ([Jetson Orin](https://developer.nvidia.com/embedded/jetson-orin) / [Jetson Thor](https://developer.nvidia.com/embedded/jetson-thor)); ship [DeepStream](https://developer.nvidia.com/deepstream-sdk) for multi-stream video analytics.
- Ship [OpenVINO](https://docs.openvino.ai/) for Intel CPU / iGPU / NPU; ship [Core ML](https://developer.apple.com/documentation/coreml) + [MLX](https://github.com/ml-explore/mlx) for Apple on-device; ship [LiteRT](https://ai.google.dev/edge/litert) (formerly TF Lite) + [MediaPipe](https://ai.google.dev/edge/mediapipe) for cross-mobile; ship [Qualcomm AI Hub](https://aihub.qualcomm.com/) / [QNN SDK](https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk) + [Hexagon NPU](https://developer.qualcomm.com/software/hexagon-dsp-sdk) for Snapdragon.
- Benchmark against [MLPerf Inference](https://mlcommons.org/benchmarks/) CV workloads for cross-vendor comparison; author an edge-deploy build-vs-adopt matrix at staff altitude.
- Cite the boundary to [`ai-infra-performance`](../../../ai-infra-performance-learning/) (peer, level 30) on deep CUDA-kernel / fused-op / TensorRT-plugin authoring.

## Chapters

1. [The compression and edge-deployment mandate](./01-the-compression-and-edge-deployment-mandate.md) — why the module exists, the artefacts it ships, the peer handoff to `ai-infra-performance`.
2. [Quantization — FP16 / BF16 / int8 / int4 with torchao, NNCF, TensorRT](./02-quantization-fp16-int8-int4.md) — dynamic / static / QAT / GPTQ / AWQ / SmoothQuant; the accuracy–latency–memory trade-off.
3. [Pruning and distillation — structured / unstructured / MobileSAM / FastSAM / DeiT / LCM](./03-pruning-and-distillation.md) — magnitude / structured pruning; teacher–student; segmentation + classification + diffusion distillation.
4. [ONNX and ONNX Runtime — the cross-platform baseline](./04-onnx-and-onnxruntime.md) — opset, exporters, Execution Providers, the lowest-common-denominator target.
5. [NVIDIA stack — TensorRT, Torch-TensorRT, Triton, DeepStream, Jetson Orin / Thor](./05-nvidia-tensorrt-triton-deepstream-jetson.md) — cloud, edge, and multi-stream video analytics on NVIDIA silicon.
6. [Intel, Apple, and cross-mobile stacks — OpenVINO, Core ML + MLX, LiteRT + MediaPipe](./06-openvino-coreml-litert.md) — the non-NVIDIA edge surfaces this role ships to.
7. [Qualcomm AI Hub, QNN SDK, and Hexagon NPU — Snapdragon deployment](./07-qualcomm-ai-hub-qnn-hexagon.md) — Android / automotive / IoT Snapdragon targets and the AI Hub workflow.
8. [MLPerf Inference benchmarking and the edge-deploy build-vs-adopt matrix](./08-mlperf-and-build-vs-adopt-matrix.md) — cross-vendor comparison; the staff-altitude decision artefact; the `ai-infra-performance` boundary.

## Structure

- `01-…md` … `08-…md`: lecture chapters (above).
- `exercises/`: per-exercise prompts.
- `labs/`: long-form hands-on labs (scaffolded).
- `quizzes/`: knowledge checks (scaffolded).
- `resources.md`: external references and curated reading list.

## Position in the curriculum

- **Upstream**: [mod-102 (deep CV architectures)](../mod-102-deep-cv-architectures-and-pretraining/) supplies the backbones that get quantized, pruned, and distilled; [mod-103 (detection / segmentation / tracking)](../mod-103-detection-segmentation-tracking-production/) supplies the detectors and segmenters compressed for edge; [mod-105 (VLMs)](../mod-105-vision-language-and-multimodal-models/) supplies the VLMs quantized to int4 with GPTQ / AWQ / SmoothQuant; [mod-106 (generative vision)](../mod-106-generative-vision-and-diffusion/) supplies the diffusion models distilled to few-step with LCM / LCM-LoRA; [mod-108 (CV evaluation)](../mod-108-cv-evaluation-robustness-and-safety/) supplies the eval-under-compression discipline that every number in this module is reported against.
- **Downstream**: [mod-110 (perception for autonomous systems)](../mod-110-perception-for-autonomous-systems/) consumes the Jetson / QNN deployment craft at AV / robotics / XR latency budgets; [mod-111 (CV verticals)](../mod-111-cv-verticals-medical-geospatial-industrial/) consumes the medical / industrial / retail edge-deploy surfaces; [mod-112 (staff-scope)](../mod-112-staff-scope-cv-program-leadership/) consumes the build-vs-adopt matrix as a portfolio-level decision artefact.
- **Peer handoffs**: deep CUDA-kernel / fused-op / TensorRT-plugin authoring → [`ai-infra-performance`](../../../ai-infra-performance-learning/) (peer, level 30); distributed-training platform engineering of QAT / distillation runs → [`training-pipeline-engineer`](../../../training-pipeline-engineer-learning/) (peer, level 25); serving-plane operation of Triton / OpenVINO Model Server → [`ai-infra-mlops`](../../../ai-infra-mlops-learning/) (peer, level 25); evaluation of the compressed model against the uncompressed baseline → [`model-evaluation-engineer`](../../../model-evaluation-engineer-learning/) (peer, level 30).
