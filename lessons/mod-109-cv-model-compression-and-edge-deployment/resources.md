# Resources for mod-109-cv-model-compression-and-edge-deployment

Curated references for the chapters and exercises in this module. Grouped by topic; each entry includes what to read it for.

## The mandate + cross-cutting (chapter 01)

- [NVIDIA — MLPerf Inference Submissions and the Inference Rules Document](https://mlcommons.org/benchmarks/inference-edge/). The cross-vendor benchmark that grounds chapter 08.
- [`torchao` repo (PyTorch Foundation)](https://github.com/pytorch/ao). PyTorch-native quantization + sparsity + low-bit optimizers.
- [Intel NNCF repo](https://github.com/openvinotoolkit/nncf). OpenVINO-aligned compression toolkit.
- [NVIDIA TensorRT Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer). NVIDIA-aligned quantization + sparsity + distillation.
- [AI Edge Torch (Google)](https://github.com/google-ai-edge/ai-edge-torch). PyTorch → LiteRT converter.
- [ONNX](https://onnx.ai/) + [ONNX Runtime](https://onnxruntime.ai/). Cross-platform baseline.

## Quantization (chapter 02)

### Foundational

- Jacob, Kligys, Chen, Zhu, Tang, Howard, Adam, Kalenichenko — [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference (CVPR 2018, arXiv:1712.05877)](https://arxiv.org/abs/1712.05877). INT8 QAT origin.
- Krishnamoorthi — [Quantizing deep convolutional networks for efficient inference (arXiv:1806.08342)](https://arxiv.org/abs/1806.08342). Early practitioner survey.
- Nagel, Fournarakis, Amjad, Bondarenko, van Baalen, Blankevoort — [A White Paper on Neural Network Quantization (arXiv:2106.08295)](https://arxiv.org/abs/2106.08295). The canonical reference.
- Gholami, Kim, Dong, Yao, Mahoney, Keutzer — [A Survey of Quantization Methods for Efficient Neural Network Inference (arXiv:2103.13630)](https://arxiv.org/abs/2103.13630).

### Advanced PTQ + QAT

- Nagel, van Baalen, Blankevoort, Welling — [Cross-Layer Equalization + Bias Correction (ICCV 2019, arXiv:1906.04721)](https://arxiv.org/abs/1906.04721).
- Nagel, Amjad, van Baalen, Louizos, Blankevoort — [Adaptive Rounding / AdaRound (ICML 2020, arXiv:2004.10568)](https://arxiv.org/abs/2004.10568).
- Esser, McKinstry, Bablani, Appuswamy, Modha — [Learned Step-Size Quantization / LSQ (ICLR 2020, arXiv:1902.08153)](https://arxiv.org/abs/1902.08153).
- Choi, Wang, Venkataramani, Chuang, Srinivasan, Gopalakrishnan — [PACT (arXiv:1805.06085)](https://arxiv.org/abs/1805.06085). Activation clipping.
- Banner, Nahshan, Hoffer, Soudry — [Post Training 4-bit Quantization of Convolutional Networks for Rapid-Deployment (NeurIPS 2019)](https://arxiv.org/abs/1810.05723).

### LLM / VLM — int4 and activation-quantization

- Frantar, Ashkboos, Hoefler, Alistarh — [GPTQ (ICLR 2023, arXiv:2210.17323)](https://arxiv.org/abs/2210.17323); [`AutoGPTQ`](https://github.com/AutoGPTQ/AutoGPTQ).
- Lin, Tang, Tang, Yang, Chen, Wang, Dang, Han — [AWQ (MLSys 2024, arXiv:2306.00978)](https://arxiv.org/abs/2306.00978); [`llm-awq`](https://github.com/mit-han-lab/llm-awq); [`AutoAWQ`](https://github.com/casper-hansen/AutoAWQ).
- Xiao, Lin, Seznec, Wu, Demouth, Han — [SmoothQuant (ICML 2023, arXiv:2211.10438)](https://arxiv.org/abs/2211.10438).
- Dettmers, Lewis, Belkada, Zettlemoyer — [LLM.int8() (NeurIPS 2022, arXiv:2208.07339)](https://arxiv.org/abs/2208.07339).
- Shao, Chen, Zhang, Chen, Lin, Sun, Zhang, Yang — [OmniQuant (ICLR 2024, arXiv:2308.13137)](https://arxiv.org/abs/2308.13137).
- Chee, Cai, Kuleshov, De Sa — [QuIP (NeurIPS 2023, arXiv:2307.13304)](https://arxiv.org/abs/2307.13304).

### Diffusion quantization

- Li, Liu, Ji, Guo, Zhu, Zhao, Keutzer — [Q-Diffusion (ICCV 2023, arXiv:2302.04304)](https://arxiv.org/abs/2302.04304).
- Shang, Yuan, Xie, Wu, Yan — [PTQ4DM (arXiv:2211.02048)](https://arxiv.org/abs/2211.02048).
- He, Liu, Qian, Wang, Hu, Lin, Chen, Yan — [EfficientDM (ICLR 2024, arXiv:2310.03270)](https://arxiv.org/abs/2310.03270).

### Toolkits

- [`torchao`](https://github.com/pytorch/ao). PyTorch-native.
- [`torch.ao.quantization`](https://pytorch.org/docs/stable/quantization.html). Legacy PyTorch path; still supported.
- [Intel NNCF](https://github.com/openvinotoolkit/nncf) + [NNCF docs](https://docs.openvino.ai/2024/openvino-workflow/model-optimization.html).
- [TensorRT Quantization Toolkit for PyTorch](https://docs.nvidia.com/deeplearning/tensorrt/latest/).
- [NVIDIA TensorRT Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer).
- [Qualcomm AIMET](https://github.com/quic/aimet) and [AIMET docs](https://quic.github.io/aimet-pages/).
- [Apple `coremltools.optimize`](https://apple.github.io/coremltools/docs-guides/source/opt-whats-new.html).
- [TensorFlow Model Optimization Toolkit](https://www.tensorflow.org/model_optimization).

## Pruning + distillation (chapter 03)

### Pruning — foundational

- Han, Pool, Tran, Dally — [Learning both Weights and Connections for Efficient Neural Networks (NeurIPS 2015, arXiv:1506.02626)](https://arxiv.org/abs/1506.02626).
- Han, Mao, Dally — [Deep Compression (ICLR 2016, arXiv:1510.00149)](https://arxiv.org/abs/1510.00149).
- Li, Kadav, Durdanovic, Samet, Graf — [Pruning Filters for Efficient ConvNets (ICLR 2017, arXiv:1608.08710)](https://arxiv.org/abs/1608.08710).
- Liu, Li, Shen, Huang, Yan, Zhang — [Network Slimming (ICCV 2017, arXiv:1708.06519)](https://arxiv.org/abs/1708.06519).
- Frankle, Carbin — [The Lottery Ticket Hypothesis (ICLR 2019, arXiv:1803.03635)](https://arxiv.org/abs/1803.03635).
- Liu, Sun, Zhou, Huang, Darrell — [Rethinking the Value of Network Pruning (ICLR 2019, arXiv:1810.05270)](https://arxiv.org/abs/1810.05270).
- Michel, Levy, Neubig — [Are Sixteen Heads Really Better than One? (NeurIPS 2019, arXiv:1905.10650)](https://arxiv.org/abs/1905.10650).
- Mishra, Latorre, Pool, Stosic, Stosic, Venkatesh, Yu, Micikevicius — [Accelerating Sparse Deep Neural Networks (arXiv:2104.08378)](https://arxiv.org/abs/2104.08378). 2:4 sparsity.
- [NVIDIA — 2:4 structured sparsity blog](https://developer.nvidia.com/blog/accelerating-inference-with-sparsity-using-ampere-and-tensorrt/).

### Distillation — foundational

- Hinton, Vinyals, Dean — [Distilling the Knowledge in a Neural Network (arXiv:1503.02531)](https://arxiv.org/abs/1503.02531).
- Buciluǎ, Caruana, Niculescu-Mizil — [Model Compression (KDD 2006)](https://doi.org/10.1145/1150402.1150464).
- Romero, Ballas, Kahou, Chassang, Gatta, Bengio — [FitNets (ICLR 2015, arXiv:1412.6550)](https://arxiv.org/abs/1412.6550). Hint-based distillation.
- Tian, Krishnan, Isola — [Contrastive Representation Distillation (ICLR 2020, arXiv:1910.10699)](https://arxiv.org/abs/1910.10699).
- Gou, Yu, Maybank, Tao — [Knowledge Distillation: A Survey (IJCV 2021, arXiv:2006.05525)](https://arxiv.org/abs/2006.05525).

### Classification — DeiT family

- Touvron, Cord, Douze, Massa, Sablayrolles, Jégou — [DeiT (ICML 2021, arXiv:2012.12877)](https://arxiv.org/abs/2012.12877).
- Touvron, Cord, Jégou — [DeiT III (ECCV 2022, arXiv:2204.07118)](https://arxiv.org/abs/2204.07118).
- Graham, El-Nouby, Touvron, Stock, Joulin, Jégou, Douze — [LeViT (ICCV 2021, arXiv:2104.01136)](https://arxiv.org/abs/2104.01136).
- [`timm` — pretrained DeiT / LeViT / EfficientFormer / MobileViT](https://github.com/huggingface/pytorch-image-models).
- Wang, Zhang, Chen, Chen, Wu, Dai — [EfficientFormerV2 (ICCV 2023, arXiv:2212.08059)](https://arxiv.org/abs/2212.08059).
- Mehta, Rastegari — [MobileViT (ICLR 2022, arXiv:2110.02178)](https://arxiv.org/abs/2110.02178).

### Segmentation — SAM edge distillation

- Kirillov, Mintun, Ravi, Mao, Rolland, Gustafson, Xiao, Whitehead, Berg, Lo, Dollár, Girshick — [SAM (ICCV 2023, arXiv:2304.02643)](https://arxiv.org/abs/2304.02643).
- Zhang, Zou, Zhang et al. — [MobileSAM (arXiv:2306.14289)](https://arxiv.org/abs/2306.14289); [`MobileSAM` repo](https://github.com/ChaoningZhang/MobileSAM).
- Zhao, Zhu, Luo, Wang, Yu, Sun, Yan — [FastSAM (arXiv:2306.12156)](https://arxiv.org/abs/2306.12156); [`FastSAM` repo](https://github.com/CASIA-IVA-Lab/FastSAM).
- Xiong, Varadarajan, Wu, Xiang, Xiao, Liu, Wu, Iandola, Krishnamoorthi, Chandra — [EfficientSAM (CVPR 2024, arXiv:2312.00863)](https://arxiv.org/abs/2312.00863).
- Zhou, Li, Guo, Sun, Tulyakov — [EdgeSAM (arXiv:2312.06660)](https://arxiv.org/abs/2312.06660).
- Ravi, Gabeur, Hu, Hu, Ryali et al. — [SAM 2 (arXiv:2408.00714)](https://arxiv.org/abs/2408.00714).

### Diffusion — few-step distillation

- Song, Dhariwal, Chen, Sutskever — [Consistency Models (ICML 2023, arXiv:2303.01469)](https://arxiv.org/abs/2303.01469).
- Luo, Tan, Huang, Li, Zhao — [LCM — Latent Consistency Models (arXiv:2310.04378)](https://arxiv.org/abs/2310.04378).
- Luo, Tan, Patil, Gu, von Platen, Passos, Huang, Li, Zhao — [LCM-LoRA (arXiv:2311.05556)](https://arxiv.org/abs/2311.05556).
- Sauer, Lorenz, Blattmann, Rombach — [SDXL Turbo / Adversarial Diffusion Distillation (arXiv:2311.17042)](https://arxiv.org/abs/2311.17042).
- Sauer et al. — [LADD for SD3 (arXiv:2403.12015)](https://arxiv.org/abs/2403.12015).
- Yin, Gharbi, Zhang, Shechtman, Durand, Freeman — [DMD (CVPR 2024, arXiv:2311.18828)](https://arxiv.org/abs/2311.18828); [DMD2 (arXiv:2405.14867)](https://arxiv.org/abs/2405.14867).
- Ren, Xia, Huang, Chen, Lu, Jia, Sun, Fan — [Hyper-SD (arXiv:2404.13686)](https://arxiv.org/abs/2404.13686).
- Salimans, Ho — [Progressive Distillation for Fast Sampling of Diffusion Models (ICLR 2022, arXiv:2202.00512)](https://arxiv.org/abs/2202.00512).
- Meng, Rombach, Gao, Kingma, Ermon, Ho, Salimans — [On Distillation of Guided Diffusion Models (CVPR 2023, arXiv:2210.03142)](https://arxiv.org/abs/2210.03142).
- [`diffusers` — `LCMScheduler` + LCM-LoRA guide](https://huggingface.co/docs/diffusers/using-diffusers/inference_with_lcm_lora).

## ONNX + ONNX Runtime (chapter 04)

- [ONNX spec (`onnx/onnx`)](https://github.com/onnx/onnx).
- [ONNX Operator Changelog](https://github.com/onnx/onnx/blob/main/docs/Changelog.md).
- [ONNX Runtime documentation](https://onnxruntime.ai/docs/).
- [ORT Execution Providers list](https://onnxruntime.ai/docs/execution-providers/).
- [ORT performance tuning + profiling tools](https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html).
- [ONNX Runtime GenAI](https://onnxruntime.ai/docs/genai/). LLM / VLM path.
- [`onnx-simplifier`](https://github.com/daquexian/onnx-simplifier). Cleans up exported graphs.
- [`polygraphy` (part of TensorRT OSS)](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy). ONNX / TRT debugging toolbox.
- PyTorch — [`torch.onnx` documentation + dynamo exporter](https://pytorch.org/docs/stable/onnx.html).

## NVIDIA stack — TensorRT / Triton / DeepStream / Jetson (chapter 05)

### TensorRT

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/).
- [TensorRT Quantized Types](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-quantized-types.html).
- [TensorRT OSS repo](https://github.com/NVIDIA/TensorRT).
- [Torch-TensorRT](https://pytorch.org/TensorRT/); [repo](https://github.com/pytorch/TensorRT).
- [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) for VLM LLM-half deployment.
- [NVIDIA TensorRT Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer).
- NVIDIA Developer Blog — [Accelerating Inference with Sparsity](https://developer.nvidia.com/blog/accelerating-inference-with-sparsity-using-ampere-and-tensorrt/).
- Vanholder — [Efficient Inference with TensorRT (GTC presentation)](https://developer.nvidia.com/gtc/2016/presentation/s6136-efficient-inference-with-tensorrt.pdf).

### Triton Inference Server

- [Triton Inference Server docs](https://docs.nvidia.com/deeplearning/triton-inference-server/latest/).
- [Triton Inference Server repo](https://github.com/triton-inference-server/server).
- [Triton Model Analyzer](https://github.com/triton-inference-server/model_analyzer).
- [Triton Python Backend](https://github.com/triton-inference-server/python_backend).
- [Triton Perf Analyzer](https://github.com/triton-inference-server/perf_analyzer).
- [Triton Ensembles documentation](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/architecture.html#ensemble-models).

### DeepStream

- [NVIDIA DeepStream SDK](https://developer.nvidia.com/deepstream-sdk).
- [DeepStream documentation](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_Overview.html).
- [`deepstream_python_apps` repo](https://github.com/NVIDIA-AI-IOT/deepstream_python_apps).
- [`deepstream-services-library`](https://github.com/prominenceai/deepstream-services-library). Higher-level Python wrapping.
- [NVIDIA Metropolis — reference applications](https://developer.nvidia.com/metropolis).

### Jetson

- [NVIDIA Jetson developer documentation](https://developer.nvidia.com/embedded/develop/software).
- [JetPack SDK](https://developer.nvidia.com/embedded/jetpack).
- [Jetson Orin family](https://developer.nvidia.com/embedded/jetson-orin).
- [Jetson Thor family](https://developer.nvidia.com/embedded/jetson-thor).
- [`jetson-stats` / `jtop`](https://github.com/rbonghi/jetson_stats).
- [NGC Jetson containers](https://catalog.ngc.nvidia.com/containers?filters=platform%7CJetson). Pinned OS + framework images.
- [NVIDIA — Jetson AI Lab](https://www.jetson-ai-lab.com/). Community recipes for VLMs / LLMs on Jetson.

## Intel OpenVINO (chapter 06)

- [OpenVINO documentation](https://docs.openvino.ai/).
- [OpenVINO on GitHub](https://github.com/openvinotoolkit/openvino).
- [NNCF repo](https://github.com/openvinotoolkit/nncf).
- [OpenVINO Model Server (OVMS)](https://github.com/openvinotoolkit/model_server).
- [OpenVINO Notebooks (examples)](https://github.com/openvinotoolkit/openvino_notebooks).
- [Intel NPU documentation (plug-in)](https://docs.openvino.ai/2024/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html).
- [`benchmark_app` user guide](https://docs.openvino.ai/2024/learn-openvino/openvino-samples/benchmark-tool.html).

## Apple Core ML + MLX (chapter 06)

### Core ML

- [Core ML framework](https://developer.apple.com/documentation/coreml).
- [`coremltools` documentation](https://apple.github.io/coremltools/).
- [Core ML Tools — optimize](https://apple.github.io/coremltools/docs-guides/source/opt-whats-new.html).
- [Core ML Converters conference talks (WWDC)](https://developer.apple.com/videos/wwdc2024/) (search "Core ML", "optimize ML").
- [Apple — ml-stable-diffusion repo](https://github.com/apple/ml-stable-diffusion).
- [Apple — Create ML](https://developer.apple.com/documentation/createml).
- [Core ML Performance Report in Xcode](https://developer.apple.com/documentation/xcode/examining-the-machine-learning-model-used-by-an-app).

### MLX

- [MLX repo](https://github.com/ml-explore/mlx).
- [MLX examples](https://github.com/ml-explore/mlx-examples).
- [Hugging Face — mlx-community models](https://huggingface.co/mlx-community).
- Hannun, Hagiwara, Tamhane — [MLX overview (Apple)](https://ml-explore.github.io/mlx/build/html/index.html).

## LiteRT + MediaPipe (chapter 06)

### LiteRT

- [LiteRT documentation](https://ai.google.dev/edge/litert).
- [`tensorflow/tensorflow` LiteRT source](https://github.com/tensorflow/tensorflow/tree/master/tensorflow/lite).
- [AI Edge Torch (PyTorch → LiteRT)](https://github.com/google-ai-edge/ai-edge-torch).
- [LiteRT benchmark tools](https://ai.google.dev/edge/litert/performance/measurement).
- [LiteRT delegates — GPU, NNAPI, Core ML, Hexagon, QNN](https://ai.google.dev/edge/litert/performance/delegates).

### MediaPipe

- [MediaPipe documentation](https://ai.google.dev/edge/mediapipe).
- [MediaPipe Tasks API](https://ai.google.dev/edge/mediapipe/solutions/tasks).
- [MediaPipe Model Maker](https://ai.google.dev/edge/mediapipe/solutions/model_maker).
- [MediaPipe on GitHub](https://github.com/google-ai-edge/mediapipe).
- Lugaresi et al. — [MediaPipe: A Framework for Building Perception Pipelines (arXiv:1906.08172)](https://arxiv.org/abs/1906.08172).

## Qualcomm — AI Hub + QNN + Hexagon + AIMET (chapter 07)

- [Qualcomm AI Hub](https://aihub.qualcomm.com/) and [`qai-hub` Python docs](https://app.aihub.qualcomm.com/docs/).
- [Qualcomm AI Hub Models repo](https://github.com/quic/ai-hub-models).
- [Qualcomm AI Engine Direct SDK (QNN SDK)](https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk).
- [QNN HTP supported ONNX ops](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-50/supported_onnx_ops.html).
- [Qualcomm Hexagon DSP SDK](https://developer.qualcomm.com/software/hexagon-dsp-sdk).
- [AIMET repo](https://github.com/quic/aimet) and [AIMET docs](https://quic.github.io/aimet-pages/).
- [Qualcomm Neural Processing SDK (legacy SNPE)](https://www.qualcomm.com/developer/artificial-intelligence) — now subsumed by QNN.
- [Snapdragon Ride Platform](https://www.qualcomm.com/products/automotive/automated-driving/snapdragon-ride-platform).
- [Snapdragon XR2 Gen 2](https://www.qualcomm.com/products/mobile/snapdragon/xr-vr-ar/snapdragon-xr2-gen-2-platform).

## MLPerf Inference + benchmarking (chapter 08)

- [MLCommons benchmarks](https://mlcommons.org/benchmarks/).
- [MLPerf Inference — Datacenter](https://mlcommons.org/benchmarks/inference-datacenter/).
- [MLPerf Inference — Edge](https://mlcommons.org/benchmarks/inference-edge/).
- [MLPerf Inference — Mobile](https://mlcommons.org/benchmarks/inference-mobile/).
- [MLPerf Tiny](https://mlcommons.org/benchmarks/inference-tiny/).
- [MLPerf Inference rules (current)](https://github.com/mlcommons/inference_policies).
- [LoadGen repo](https://github.com/mlcommons/inference/tree/master/loadgen).
- Reddi, Cheng, Kanter, Mattson, Schmuelling, Wu, Anderson et al. — [MLPerf Inference Benchmark (ISCA 2020, arXiv:1911.02549)](https://arxiv.org/abs/1911.02549). Foundational paper.
- Kanter, Tschand, Mattson et al. — [MLPerf: An industry standard benchmark suite for machine learning performance (IEEE Micro 2020)](https://doi.org/10.1109/MM.2020.2974843).

## Related benchmarks

- [AI-Benchmark (Mobile)](https://ai-benchmark.com/). Handset-focused.
- [GeekBench ML](https://www.geekbench.com/ml/). Cross-device CV benchmark.

## Peer-track and internal cross-references

- [mod-101 — role and perception-stack architecture](../mod-101-cv-role-and-perception-stack-architecture/).
- [mod-102 — deep CV architectures + pretraining](../mod-102-deep-cv-architectures-and-pretraining/). Supplies backbones that get compressed.
- [mod-103 — detection / segmentation / tracking](../mod-103-detection-segmentation-tracking-production/). Supplies detectors + segmenters for exercise-01 / 04 / 05 / 06 / 07.
- [mod-105 — vision-language models](../mod-105-vision-language-and-multimodal-models/). Supplies VLMs quantized to int4 (exercise-01).
- [mod-106 — generative vision + diffusion](../mod-106-generative-vision-and-diffusion/). Supplies diffusion models distilled with LCM / LCM-LoRA (exercise-03).
- [mod-107 — CV data engineering + synthetic data](../mod-107-cv-data-engineering-and-synthetic-data/). Supplies calibration-set discipline + Datasheets.
- [mod-108 — CV evaluation + robustness + safety](../mod-108-cv-evaluation-robustness-and-safety/). Supplies the eval-under-compression methodology.
- [mod-110 — perception for autonomous systems](../mod-110-perception-for-autonomous-systems/). Consumes Jetson / QNN edge-deploy craft at AV / robotics / XR budgets.
- [mod-111 — CV verticals (medical / geospatial / industrial)](../mod-111-cv-verticals-medical-geospatial-industrial/). Consumes vertical-specific edge-deploy surfaces.
- [mod-112 — staff scope / program leadership](../mod-112-staff-scope-cv-program-leadership/). Consumes the build-vs-adopt matrix as a portfolio-level decision artefact.
- `ai-infra-performance` (peer, level 30). Deep CUDA / TensorRT-plugin / Hexagon-kernel authoring.
- `training-pipeline-engineer` (peer, level 25). Distributed-training platform for QAT / distillation.
- `ai-infra-mlops` (peer, level 25). Serving-fleet operation (Triton, OVMS).
- `model-evaluation-engineer` (peer, level 30). Benchmark / statistical / calibration methodology depth.
- `fine-tuning-engineer` (peer, level 30). Generative / VLM post-training depth.
- `ai-eval-engineer` (peer, level 30). App-layer VLM / agentic eval harness.
- `ai-risk-engineer` (peer, level 25). Risk-register packaging of compressed-model deployments.
