# Resources for mod-112-staff-scope-cv-program-leadership

Curated references for the chapters and exercises in this module. Grouped by topic; each entry includes what to read it for.

## The staff-IC role and the staff / manager boundary (chapters 01 + 06)

### Books

- Will Larson — [*Staff Engineer: Leadership Beyond the Management Track* (2021)](https://staffeng.com/book/). The canonical reference for the staff-IC role; chapters on archetypes, scope, and the staff / manager boundary.
- Tanya Reilly — [*The Staff Engineer's Path* (O'Reilly 2022)](https://www.oreilly.com/library/view/the-staff-engineers/9781098118723/). Operationalises the staff-IC role (big-picture, execution, level-up).
- Camille Fournier — [*The Manager's Path* (O'Reilly 2017)](https://www.oreilly.com/library/view/the-managers-path/9781491973882/). The engineering-manager counterpart; read chapters 3–7 for the boundary between IC and manager roles.
- Lara Hogan — [*Resilient Management* (A Book Apart 2019)](https://abookapart.com/products/resilient-management). Short, practical; useful for the staff-IC who collaborates with engineering managers.

### Online

- [StaffEng.com](https://staffeng.com/) — essay collection on staff-IC role patterns and promotion stories.
- Charity Majors — [*The Engineer / Manager Pendulum*](https://charity.wtf/2017/05/11/the-engineer-manager-pendulum/). The IC / manager-lane framing.
- [Rands in Repose](https://randsinrepose.com/) — the classic engineering-management blog; frequent treatments of the staff-IC-vs-manager boundary.
- Will Larson — [*Lethain.com — writings on staff eng + management*](https://lethain.com/).

## Roadmap + build-vs-adopt framing (chapter 02)

### CV / ML platform categories

- [Label Studio](https://labelstud.io/) + [HumanSignal](https://humansignal.com/) (labelling, general-purpose, Apache-2.0 + commercial).
- [CVAT](https://www.cvat.ai/) (labelling, dense image + video, MIT).
- [Supervisely](https://supervisely.com/) (labelling, 3D + LiDAR, commercial).
- [Roboflow](https://roboflow.com/) (labelling, detection-focused, commercial + free tier).
- [Scale AI (Rapid / Nucleus)](https://scale.com/) (labelling-as-a-service, commercial).
- [SuperAnnotate](https://www.superannotate.com/) (labelling, enterprise, commercial).
- [Encord](https://encord.com/) (labelling + active learning, commercial).
- [MONAI Label](https://github.com/Project-MONAI/MONAILabel) (medical labelling, Apache-2.0).
- [3D Slicer](https://www.slicer.org/) (medical imaging viewer + annotation).
- [QGIS](https://qgis.org/) (geospatial GIS + labelling, GPL).
- [Groundwork](https://groundwork.azavea.com/) (geospatial polygon annotation).

- [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac-sim) + [Omniverse](https://www.nvidia.com/en-us/omniverse/) (robotics sim).
- [CARLA](https://carla.org/) (AV sim, MIT).
- [Applied Intuition](https://www.appliedintuition.com/) (AV sim + testing, commercial).
- [Cognata](https://www.cognata.com/) / [rFpro](https://rfpro.com/) / [Parallel Domain](https://paralleldomain.com/) (AV sim specialists, commercial).
- [Unreal Engine](https://www.unrealengine.com/) / [Unity](https://unity.com/) (generic 3D engines + CV plugins).
- [AirSim (ARCHIVED)](https://github.com/microsoft/AirSim) / [Colosseum (AirSim fork)](https://github.com/CodexLabsLLC/Colosseum) (open-source AV / drone sim).
- [Habitat / Habitat-Sim](https://aihabitat.org/) (embodied-agent sim, MIT).

- [Weights & Biases](https://wandb.ai/) (experiment tracking + model registry, commercial + free academic).
- [MLflow](https://mlflow.org/) (experiment tracking + model registry, Apache-2.0).
- [Neptune](https://neptune.ai/) (metadata-first tracking, commercial).
- [Comet](https://www.comet.com/) (experiment tracking, commercial + free tier).
- [TensorBoard](https://www.tensorflow.org/tensorboard) (tracking / viz, Apache-2.0).
- [Aim](https://aimstack.io/) (open-source W&B-like, Apache-2.0).

- [Hugging Face Hub (private)](https://huggingface.co/docs/hub/index) (model registry + collaboration).
- [SageMaker Model Registry](https://docs.aws.amazon.com/sagemaker/latest/dg/model-registry.html) (AWS).
- [Vertex AI Model Registry](https://cloud.google.com/vertex-ai/docs/model-registry/introduction) (GCP).

- [NVIDIA Triton Inference Server](https://github.com/triton-inference-server/server) (multi-framework serving, BSD-3-Clause).
- [Ray Serve](https://docs.ray.io/en/latest/serve/index.html) (Python-native pipeline serving, Apache-2.0).
- [TorchServe](https://pytorch.org/serve/) (PyTorch serving, Apache-2.0).
- [KServe](https://kserve.github.io/website/) (K8s-native serving, Apache-2.0).
- [BentoML](https://www.bentoml.com/) (Pythonic serving packaging, Apache-2.0).
- [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo) (distributed inference engine, Apache-2.0).
- [Modal](https://modal.com/), [Replicate](https://replicate.com/), [RunPod](https://www.runpod.io/) (hosted inference).

- [Arize Phoenix](https://phoenix.arize.com/) (OSS tracing + eval, Elastic v2).
- [Arize AI](https://arize.com/) (hosted monitoring, commercial).
- [Fiddler](https://www.fiddler.ai/) (monitoring + explainability, commercial).
- [Evidently](https://www.evidentlyai.com/) (OSS drift + data-quality library, Apache-2.0 + commercial).
- [WhyLabs](https://whylabs.ai/) (streaming data-quality, commercial + free tier).
- [Datadog LLM Observability](https://www.datadoghq.com/product/llm-observability/) + [Datadog Model Monitoring](https://www.datadoghq.com/product/monitors/) (commercial).

### Decision-record discipline

- [Architecture Decision Records (ADR)](https://adr.github.io/). The standard format for recording architectural decisions (chapter 04 hub + exercise-01 roadmap).
- Michael Nygard — [*Documenting Architecture Decisions* (2011)](https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions). The original ADR post.
- [Markdown-ADR tool `adr-tools`](https://github.com/npryce/adr-tools).

## Paper-reading cadence + CV research venues (chapter 03)

### Conferences

- [CVPR](https://cvpr.thecvf.com/) — Conference on Computer Vision and Pattern Recognition (CVF / IEEE).
- [ICCV](https://iccv.thecvf.com/) — International Conference on Computer Vision (CVF / IEEE).
- [ECCV](https://eccv.ecva.net/) — European Conference on Computer Vision (CVF / ECVA).
- [NeurIPS](https://neurips.cc/) — Advances in Neural Information Processing Systems.
- [ICLR](https://iclr.cc/) — International Conference on Learning Representations.
- [MICCAI](https://miccai.org/) — Medical Image Computing and Computer-Assisted Intervention.
- [ICRA](https://www.ieee-ras.org/) / [IROS](https://www.ieee-ras.org/) — robotics (IEEE RAS).
- [CoRL](https://www.corl.org/) — Conference on Robot Learning.
- [SIGGRAPH](https://www.siggraph.org/) / [SIGGRAPH Asia](https://asia.siggraph.org/) — graphics + generative + 3D.
- [IGARSS](https://www.ieee-igarss.org/) — geoscience + remote sensing (IEEE GRSS).
- [3DV](https://3dvconf.github.io/) — 3D Vision.
- [WACV](https://wacv2025.thecvf.com/) — applications of CV.
- [ACL](https://www.aclweb.org/portal/) / [EMNLP](https://2024.emnlp.org/) — language-side venues (VLM-relevant).

### Preprint + discovery channels

- [arXiv cs.CV](https://arxiv.org/list/cs.CV/recent). The actual publication cadence of CV.
- [Hugging Face Daily Papers](https://huggingface.co/papers). Curated daily arXiv roundup.
- [Papers With Code](https://paperswithcode.com/). Benchmarks + reimplementations.
- [OpenReview](https://openreview.net/). ICLR + NeurIPS open-review proceedings.

### Open proceedings

- [CVF Open Access](https://openaccess.thecvf.com/). Full-text proceedings for CVPR / ICCV / ECCV / WACV.
- [NeurIPS Proceedings](https://papers.nips.cc/).
- [ICLR Proceedings](https://iclr.cc/).

## Model Cards, Dataset Cards, risk-register entries (chapters 04 + 05)

### Primary sources

- Mitchell et al. — [*Model Cards for Model Reporting* (FAT* 2019, arXiv:1810.03993)](https://arxiv.org/abs/1810.03993). Original Model Cards paper.
- Gebru et al. — [*Datasheets for Datasets* (CACM 2021, arXiv:1803.09010)](https://arxiv.org/abs/1803.09010). Original Datasheets paper.
- Hugging Face — [Model Card format + templates](https://huggingface.co/docs/hub/model-cards). Industry-standard markdown schema.
- Hugging Face — [Dataset Card format + templates](https://huggingface.co/docs/hub/datasets-cards).
- [Google Model Cards toolkit](https://github.com/tensorflow/model-card-toolkit). Programmatic generation.

### Risk frameworks

- [NIST AI Risk Management Framework (AI RMF 1.0, Jan 2023)](https://www.nist.gov/itl/ai-risk-management-framework). The common risk-management reference.
- [NIST AI RMF Generative AI Profile (NIST AI 600-1, July 2024)](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf). Generative-AI-specific profile.
- [NIST AI RMF Playbook](https://airc.nist.gov/AI_RMF_Knowledge_Base/Playbook). Operational playbook.
- [ISO/IEC 42001:2023 — Artificial intelligence — Management system](https://www.iso.org/standard/81230.html). AI management-system standard.
- [ISO/IEC 23894:2023 — AI risk management](https://www.iso.org/standard/77304.html). Guidance for AI risk management.
- [ISO/IEC 23053:2022 — Framework for AI systems using ML](https://www.iso.org/standard/74438.html).
- [ISO/IEC 22989:2022 — AI concepts and terminology](https://www.iso.org/standard/74296.html).
- [ISO/IEC 5338:2023 — AI system life cycle processes](https://www.iso.org/standard/81118.html).

### Regulated-vertical overlays (regulator audience)

- [FDA — AI/ML-Enabled Medical Devices list](https://www.fda.gov/medical-devices/software-medical-device-samd/artificial-intelligence-and-machine-learning-aiml-enabled-medical-devices). The real production CV-portfolio-under-regulation reference.
- [FDA — Good Machine Learning Practice (GMLP) guiding principles (2021)](https://www.fda.gov/medical-devices/software-medical-device-samd/good-machine-learning-practice-medical-device-development-guiding-principles). Cross-jurisdictional GMLP.
- [FDA — Predetermined Change Control Plans final guidance (2024)](https://www.fda.gov/media/173244/download). PCCP for ML lifecycle.
- [EU AI Act — final text (OJ 2024/1689)](https://eur-lex.europa.eu/eli/reg/2024/1689/oj) + [consolidated text and article browser](https://artificialintelligenceact.eu/). The single regulation that reaches every biometric and high-risk CV product.
- [EU MDR (Regulation 2017/745)](https://eur-lex.europa.eu/eli/reg/2017/745/oj). EU medical-device regulation.
- [ISO 14971:2019 — Risk management for medical devices](https://www.iso.org/standard/72704.html).
- [IEC 62304:2006+A1:2015 — Medical device software lifecycle](https://www.iso.org/standard/38421.html).
- [ISO 26262:2018 — Road vehicles — Functional safety](https://www.iso.org/standard/68383.html). AV functional safety.
- [ISO 21448:2022 — Safety of the Intended Functionality (SOTIF)](https://www.iso.org/standard/77490.html). AV sensor-stack safety.
- [UN ECE Regulation No. 157 — Automated Lane Keeping Systems (ALKS)](https://unece.org/transport/documents/2021/03/standards/un-regulation-no-157-automated-lane-keeping-systems-alks).
- [SAE J3016 (2021) — Levels of Driving Automation](https://www.sae.org/standards/content/j3016_202104/).
- [NIST FRVT](https://pages.nist.gov/frvt/) + [NIST IR 8280 — Demographic Effects](https://doi.org/10.6028/NIST.IR.8280). Federal-grade face-recognition reporting.
- [IMDRF SaMD risk categorisation framework](https://www.imdrf.org/documents/software-medical-device-samd-possible-framework-risk-categorization-and-corresponding-considerations).

## Adversarial robustness + ML security (chapter 05 handoff to `ai-infra-security`)

### Primary sources

- [NIST AI 100-2 (2023) — Adversarial Machine Learning: A Taxonomy and Terminology](https://doi.org/10.6028/NIST.AI.100-2e2023). The federal taxonomy for adversarial ML threats.
- [MITRE ATLAS](https://atlas.mitre.org/). ATT&CK-style matrix for adversarial ML.
- [OWASP ML Top 10](https://owasp.org/www-project-machine-learning-security-top-10/). OWASP's ML-specific top 10.
- [OWASP LLM Top 10](https://genai.owasp.org/llm-top-10/). LLM-specific (includes VLM relevance).

### Toolkits

- [Foolbox](https://github.com/bethgelab/foolbox). Adversarial-robustness toolbox.
- [Adversarial Robustness Toolbox (ART)](https://github.com/Trusted-AI/adversarial-robustness-toolbox). IBM / Linux Foundation.
- [CleverHans](https://github.com/cleverhans-lab/cleverhans). Original adversarial-attacks library.
- [RobustBench](https://github.com/RobustBench/robustbench). Standardised robustness benchmark.

## Monitoring + drift + per-slice fairness (chapter 05 + chapter 04 safety brief)

### Primary methodology

- [Arize — ML Observability Course](https://arize.com/blog-course/). Free introduction to ML observability.
- Breck et al. — [*The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction* (IEEE Big Data 2017)](https://research.google/pubs/pub46555/). ML production-readiness checklist.
- Sculley et al. — [*Hidden Technical Debt in Machine Learning Systems* (NeurIPS 2015)](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html). The foundational "ML tech debt" paper.
- Caton + Haas — [*Fairness in Machine Learning: A Survey* (ACM Computing Surveys 2024, arXiv:2010.04053)](https://arxiv.org/abs/2010.04053).

### Drift + distribution-shift

- [Evidently AI — Practical ML Monitoring](https://www.evidentlyai.com/ml-in-production/model-monitoring). Practical drift-monitoring guide.
- Rabanser et al. — [*Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift* (NeurIPS 2019, arXiv:1810.11953)](https://arxiv.org/abs/1810.11953).

## Executive communication (chapter 04 audience 5)

### Primary sources

- Barbara Minto — [*The Pyramid Principle: Logic in Writing and Thinking* (1987 / Pearson 2008)](https://www.pearson.com/en-gb/subject-catalog/p/pyramid-principle-the-logic-in-writing-and-thinking/P200000005683). The canonical executive-communication reference.
- McKinsey — [*Communicating with executives / top-down communication* blog series](https://www.mckinsey.com/capabilities/people-and-organizational-performance/our-insights/). Executive-brief patterns.
- Amazon — [*Working Backwards* (2021, Bryar + Carr)](https://www.workingbackwards.com/). The six-pager + PR-FAQ discipline.
- Jeff Bezos — [*2017 Shareholder Letter* (on PowerPoint vs six-pager)](https://www.sec.gov/Archives/edgar/data/1018724/000119312518121161/d456916dex991.htm).

## Hiring + promotion rubric design (chapter 06)

### Primary sources

- [Google re:Work — Hiring Guides](https://rework.withgoogle.com/subjects/hiring/). Hiring + interview design.
- [Levels.fyi — Engineering levels and compensation data](https://www.levels.fyi/leveling.html). Cross-industry levelling reference (useful for calibration).
- Will Larson — [*Promoting staff-plus engineers*](https://lethain.com/promoting-staff-plus/).
- Will Larson — [*Running engineering interviews*](https://lethain.com/engineering-interview-strategies/).
- Camille Fournier — [*The Manager's Path* ch. 5–7](https://www.oreilly.com/library/view/the-managers-path/9781491973882/) (performance + career ladders).
- Tanya Reilly — [*The Staff Engineer's Path* ch. 7–9](https://www.oreilly.com/library/view/the-staff-engineers/9781098118723/) (mentorship + levelling up others).

### Example ladders (public)

- [Rent the Runway engineering ladder](https://dresscode.renttherunway.com/blog/ladder). An influential public example.
- [Spotify engineering levels](https://engineering.atspotify.com/). Public write-ups.
- [CircleCI engineering competency matrix](https://github.com/CircleCI-Public/engineering-competency-matrix).
- [Monzo progression framework](https://github.com/monzo/progression-framework).
- [Patreon engineering levels](https://levels.patreon.com/).

## Cross-track peer references (handoffs)

### Peer tracks in this org

- [`principal-ml-engineer`](../../../principal-ml-engineer-learning/) — level 50. Industry-wide direction + board-level framing.
- [`staff-ml-engineer`](../../../staff-ml-engineer-learning/) — level 40, peer. Generalist staff-ML program.
- [`ai-infra-team-lead`](../../../ai-infra-team-lead-learning/) — level 40, peer. Engineering-manager path.
- [`senior-agentic-ai-engineer`](../../../senior-agentic-ai-engineer-learning/) — level 40, peer. Agentic systems.
- [`ai-infra-senior-architect`](../../../ai-infra-senior-architect-learning/) — level 40, peer. Infrastructure architecture.
- [`ai-infra-security`](../../../ai-infra-security-learning/) — level 35. Platform-scale ML/AI security.
- [`fine-tuning-engineer`](../../../fine-tuning-engineer-learning/) — level 30, peer. Generative post-training stack.
- [`model-evaluation-engineer`](../../../model-evaluation-engineer-learning/) — level 30, peer. Benchmark + statistical methodology.
- [`ai-eval-engineer`](../../../ai-eval-engineer-learning/) — level 30, peer. Application-layer VLM / agentic-vision evaluation.
- [`ai-infra-performance`](../../../ai-infra-performance-learning/) — level 30, peer. Deep CUDA / TensorRT / fused-op work.
- [`nlp-engineer`](../../../nlp-engineer-learning/) — level 30, peer. Language-side of the VLM contract.
- [`senior-ml-engineer`](../../../senior-ml-engineer-learning/) — level 30. Single-team ML engineering.
- [`training-pipeline-engineer`](../../../training-pipeline-engineer-learning/) — level 25, peer. Distributed-training platform.
- [`ai-infra-mlops`](../../../ai-infra-mlops-learning/) — level 25, peer. Fleet-side MLOps.
- [`ai-risk-engineer`](../../../ai-risk-engineer-learning/) — level 25, peer. Engineering craft of AI risk.
- [`ml-engineer`](../../../ml-engineer-learning/) — level 20. ML / PyTorch fundamentals.
- [`ai-governance-analyst`](../../../ai-governance-analyst-learning/) — level 15, peer. System-level AI-governance / compliance program.
- [`ai-infra-junior-engineer`](../../../ai-infra-junior-engineer-learning/) — level 10. Engineering-craft prerequisites.

## This track's upstream chapters

- [mod-101 — The CV engineer role and perception-stack architecture at staff altitude](../mod-101-cv-role-and-perception-stack-architecture/).
- [mod-107 chapter 06 — Dataset versioning + FiftyOne + Datasheets](../mod-107-cv-data-engineering-and-synthetic-data/).
- [mod-108 chapter 04 — Uncertainty, slices, significance](../mod-108-cv-evaluation-robustness-and-safety/).
- [mod-108 chapter 05 — Robustness + corruption + adversarial](../mod-108-cv-evaluation-robustness-and-safety/).
- [mod-108 chapter 07 — Demographic fairness + NIST FRVT](../mod-108-cv-evaluation-robustness-and-safety/).
- [mod-108 chapter 08 — Model Cards + Dataset Cards + risk-register handoff](../mod-108-cv-evaluation-robustness-and-safety/).
- [mod-109 — Model compression + edge deployment](../mod-109-cv-model-compression-and-edge-deployment/).
- [mod-110 chapter 08 — AV ML-engineering evidence slice for ISO 26262 + ISO 21448 + UNECE WP.29 R157](../mod-110-perception-for-autonomous-systems/).
- [mod-111 chapter 03 — FDA SaMD + GMLP + PCCP evidence slice](../mod-111-cv-verticals-medical-geospatial-industrial/).
- [mod-111 chapter 07 — EU AI Act biometric regulation + ai-governance-analyst handoff](../mod-111-cv-verticals-medical-geospatial-industrial/).
