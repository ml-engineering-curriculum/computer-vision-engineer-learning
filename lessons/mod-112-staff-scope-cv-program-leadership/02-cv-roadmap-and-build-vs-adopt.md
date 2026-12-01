# The CV Roadmap at Multi-Team Scope — Build-vs-Adopt Across the CV Platform Stack

## Why this matters

Every CV organisation past ~15 engineers has made six platform-layer choices — **labelling**, **synthetic data**, **experiment tracking**, **model registry**, **inference serving**, **monitoring** — whether or not anyone wrote them down. They were made by whichever team first needed each piece, often from the local optimum of "what gets us unblocked this sprint." Six months in, a second team has adopted a different labelling tool; a third team ships through a different serving stack; a fourth has no monitoring at all because it was never explicitly owned. The organisation is paying for the sum of local optima, and the staff CV engineer is now the one the VP looks at when the retrospective asks why the shipping velocity stalled.

The staff-altitude work is to **own the question at the organisation layer** before it is owned by default. The output is a **12–18-month CV roadmap** that names, for each of the six platform layers:

1. What the organisation uses today.
2. What the organisation **will use** at the end of the 18-month horizon.
3. The build-vs-adopt call for each — and why it isn't the other call.
4. The migration path, named owners, and acceptance criteria.

This chapter walks the decision frame and the six platform layers in enough depth to defend each call. The exercise is the roadmap itself.

## The decision frame — build vs. adopt is a two-by-two, not a binary

"Build vs. adopt" is a lossy phrasing for a four-way call:

| | **Core to the business** | **Not core** |
|---|---|---|
| **Table-stakes across industry** | Adopt the dominant tool; integrate deeply; own the integration layer | Adopt the dominant tool; use out of the box |
| **Differentiator for us** | **Build** — this is where the staff engineer earns the title | Buy from a specialist vendor; don't over-integrate |

Four tests to place a layer into the right quadrant:

1. **Is the layer a differentiator?** If the organisation's advantage comes from the thing, build. If the organisation's advantage comes from the model the thing serves, adopt. Example: a surgical-robot company builds a bespoke labelling tool for stereo-endoscopic video because the labelling-ontology is the product moat; a general-purpose industrial-inspection company adopts [CVAT](https://www.cvat.ai/) or [Label Studio](https://labelstud.io/) because their moat is the training-data volume, not the tool.
2. **Is there a dominant open or commercial option that already fits?** If the top-three options in the market are converging on a similar shape (e.g., all experiment-tracking tools now have runs + artifacts + a UI + an API + a Python client — the shapes have converged), adopt one and move on. If the market is still fragmented and nothing fits (e.g., 3D-volume labelling for medical imaging at scale), the build-it-yourself cost is sometimes lower than the integrate-and-fight cost.
3. **What is the total cost of ownership over three years?** Build = engineering time + opportunity cost + maintenance burden. Adopt = licence cost + integration time + lock-in risk + migration cost when the vendor changes. The TCO comparison is often lopsided in favour of adopt for table-stakes layers (serving, tracking) and in favour of build for differentiators.
4. **What happens if the chosen vendor dies / the OSS project forks / the licence changes?** Organisations that built their 2020 ML program on vendors that no longer exist or that re-licensed (the [Elasticsearch / OpenSearch split](https://www.elastic.co/blog/why-license-change-aws)) paid for the lesson. The cost of exit is a first-class input into the decision.

The call at staff altitude is **documented** — not "we chose MLflow" but "we chose MLflow because (differentiator = no), (dominant option = yes), (TCO = favourable), (exit cost = tolerable because we only use the model-registry + tracking API surface, not the full managed platform)." The documentation is what the next staff engineer reads when they inherit the roadmap.

## The six CV platform layers

### 1. Labelling

The labelling layer is the single highest-leverage CV platform layer because **labelling cost is a load-bearing bottleneck on every CV program**. Mod-107 covered the labelling-program discipline at project scope; chapter 02 is about choosing the labelling platform the organisation runs on.

**Options:**

| Tool | Licence | Strengths | When it fits |
|---|---|---|---|
| [Label Studio](https://labelstud.io/) + [Heartex](https://humansignal.com/) | Apache-2.0 + commercial | Multi-modal (image / video / audio / text); strong Python SDK; large plugin ecosystem; hosted or self-hosted | General-purpose; CV + VLM + mixed modality |
| [CVAT](https://www.cvat.ai/) | MIT | Dense image + video annotation at scale; interpolation; built-in annotators + reviewers | Dense video labelling; high-volume photographic CV |
| [Supervisely](https://supervisely.com/) | Commercial | Strong 3D support (LiDAR / point clouds); Python SDK | 3D / autonomy labelling |
| [Roboflow](https://roboflow.com/) | Commercial + free tier | Fast setup; auto-labelling with foundation models; tight YOLO integration | Smaller teams; prototyping; detection-focused |
| [Scale AI (Rapid / Nucleus)](https://scale.com/) | Commercial | Large professional labelling workforce; managed service | High-volume labelling needing adjudicated labels at speed |
| [SuperAnnotate](https://www.superannotate.com/) | Commercial | Strong CV + document annotation; QA workflows | Enterprise-grade labelling with vendor QA |
| [Encord](https://encord.com/) | Commercial | Active learning + model-assisted labelling; medical-imaging DICOM support | Teams running active-learning loops in production |
| [MONAI Label](https://github.com/Project-MONAI/MONAILabel) + [3D Slicer](https://www.slicer.org/) | Apache-2.0 | 3D medical imaging; DICOM/NIfTI-native; radiologist-UX | Medical CV (per [mod-111 chapter 02](../mod-111-cv-verticals-medical-geospatial-industrial/02-medical-imaging-dicom-monai-nnunet.md)) |
| [QGIS](https://qgis.org/) + [Groundwork](https://groundwork.azavea.com/) | GPL + commercial | Geospatial polygon annotation; multi-CRS | Geospatial CV (per [mod-111 chapter 04](../mod-111-cv-verticals-medical-geospatial-industrial/04-geospatial-remote-sensing-multispectral-change-detection.md)) |

**Decision rule.** Adopt the dominant general-purpose tool ([Label Studio](https://labelstud.io/) or [CVAT](https://www.cvat.ai/)) **and** the vertical-specific tool where it is non-negotiable ([MONAI Label](https://github.com/Project-MONAI/MONAILabel) for medical, [QGIS](https://qgis.org/) + CRS-aware tooling for geospatial, [Supervisely](https://supervisely.com/) for LiDAR / 3D). Build **only** the integration layer — the glue that pushes labels into the versioned-dataset store (per [mod-107 chapter 06](../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md)), runs the QA + adjudication protocol the organisation uses, and surfaces inter-rater metrics in the same place as model metrics.

**Common failure mode.** Each team adopts a different labelling tool because "ours was already set up." Six months later the organisation has four labelling pipelines, four Datasheet templates, four adjudication protocols, and a Model Card template that can't be compared across teams. The staff engineer's job is to force the convergence early.

**When to build.** If labelling is the actual differentiator (e.g., a company whose product is a labelled dataset at a specific sub-vertical — think HD maps for autonomy), the labelling platform is first-class product and the build-it decision is defensible. Even then, build **on top of** an OSS foundation (fork [CVAT](https://www.cvat.ai/) or extend [Label Studio](https://labelstud.io/)) rather than starting blank.

### 2. Synthetic data

Synthetic-data platforms span two shapes: **physics-based simulators** (Isaac Sim / CARLA / Applied Intuition) and **generative-model-based synthesis** (diffusion-based, per [mod-106](../mod-106-generative-vision-and-diffusion/) and [mod-107](../mod-107-cv-data-engineering-and-synthetic-data/)).

**Options:**

| Tool | Licence | Strengths | When it fits |
|---|---|---|---|
| [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac-sim) / [Omniverse](https://www.nvidia.com/en-us/omniverse/) | Commercial free tier | Robotics simulation; physics; sensor models; Isaac Lab for RL | Robotics perception, warehouse, industrial |
| [CARLA](https://carla.org/) | MIT | AV simulation; sensor + weather; open community | AV perception (per [mod-110 chapter 05](../mod-110-perception-for-autonomous-systems/)) |
| [Applied Intuition](https://www.appliedintuition.com/) | Commercial | AV sim + testing platform; scenario authoring | AV OEMs + Tier-1s with budget |
| [Cognata](https://www.cognata.com/) / [rFpro](https://rfpro.com/) / [Parallel Domain](https://paralleldomain.com/) | Commercial | AV sim specialists | Depth where CARLA is insufficient |
| [Unreal Engine](https://www.unrealengine.com/) / [Unity](https://unity.com/) + CV plugins | Commercial / royalty | Generic 3D; AirSim / UnrealROX / Perception plugin | Custom sim; AR / XR; game-engine-adjacent CV |
| [Habitat / Habitat-Sim](https://aihabitat.org/) | MIT | Embodied-agent sim; indoor nav | Research + indoor-robot perception |
| Diffusion-based synthesis ([SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0), [FLUX.1](https://huggingface.co/black-forest-labs), [ControlNet](https://github.com/lllyasviel/ControlNet)) | Mixed | Long-tail augmentation; counterfactuals | Per [mod-106](../mod-106-generative-vision-and-diffusion/) + [mod-107](../mod-107-cv-data-engineering-and-synthetic-data/) |

**Decision rule.** For physics-sim: adopt the dominant tool for the vertical. For AV, that is typically [CARLA](https://carla.org/) as the free baseline + one commercial tool (if budget allows) for coverage depth; for robotics, [Isaac Sim](https://developer.nvidia.com/isaac-sim). For generative synthesis: adopt [Diffusers](https://github.com/huggingface/diffusers) + the open-weight model families, build the organisation-specific pipeline (prompt library, [ControlNet](https://github.com/lllyasviel/ControlNet) conditioning stack, dataset-mix policy per [mod-107 chapter 05](../mod-107-cv-data-engineering-and-synthetic-data/)) on top.

**Common failure mode.** The organisation invests in a bespoke sim because "nothing fits" and ends up with a bad CARLA with higher maintenance cost. Alternatively: diffusion-based synthetic data is generated without a documented policy for sim-to-real mix and the training set becomes polluted with generated images whose provenance the organisation cannot defend to a regulator ([EU AI Act Article 10(2)](https://artificialintelligenceact.eu/article/10/) data-governance requirements for high-risk systems, [FDA GMLP Principle 3](https://www.fda.gov/medical-devices/software-medical-device-samd/good-machine-learning-practice-medical-device-development-guiding-principles)).

### 3. Experiment tracking

Experiment tracking stores the per-run metadata — hyperparameters, metrics, artefacts, code hashes, data hashes — that makes training-run provenance auditable. This is the cheapest layer to get wrong and the most expensive to fix later: a model trained in 2024 without run-provenance cannot be shown to a regulator in 2026.

**Options:**

| Tool | Licence | Strengths | Trade-offs |
|---|---|---|---|
| [Weights & Biases](https://wandb.ai/) | Commercial + free academic | Rich UI; sweeps; strong artifact + model-registry integration; tables / media logging | Vendor lock-in on UI; data lives at W&B (unless self-hosted) |
| [MLflow](https://mlflow.org/) | Apache-2.0 | Fully open; self-hosted; extensive plugin ecosystem; native in Databricks | UI less polished; artefact storage you own |
| [Neptune](https://neptune.ai/) | Commercial | Strong metadata-first design; good for long-running experiments | Smaller community |
| [Comet](https://www.comet.com/) | Commercial + free tier | Good experiment comparison; reports | Similar niche to W&B |
| [TensorBoard](https://www.tensorflow.org/tensorboard) | Apache-2.0 | Ships with PyTorch + TF | No team-level persistence by default |
| [Aim](https://aimstack.io/) | Apache-2.0 | OSS W&B-like UI | Smaller ecosystem |

**Decision rule.** This is the canonical "adopt, don't build" layer. The question is **which** of the dominant options, not whether to build. For a team under the regulatory burden (medical-imaging or AV) **self-hosted [MLflow](https://mlflow.org/)** is often the correct call because the data can stay in the organisation's audited infrastructure; for a product-ML team without a strict data-residency requirement, hosted [Weights & Biases](https://wandb.ai/) is operationally light and composes well with [W&B Artifacts](https://docs.wandb.ai/guides/artifacts/) as the model registry.

**Build only** the standard logging-adapter: a single Python wrapper every training script in the organisation calls that logs the same metadata keys, the same metric names, the same artefact structure. This is the thing that makes cross-team metric aggregation (chapter 05 risk-register consumption) possible.

**Common failure mode.** Two teams use W&B, one uses MLflow, one logs to text files and S3. Cross-team metric aggregation becomes a manual quarterly task. The register (chapter 05) cannot be reliably updated. The staff engineer's job is to kill this before it entrenches.

### 4. Model registry

The model registry is where **models become auditable artefacts**: each registered model has a name, a version, a stage (dev / staging / prod), a lineage pointer to the training run, and an attached Model Card. The registry is the **unit of deployment** — infrastructure pulls from the registry, monitoring annotates the registry entry, incidents tie back to a registry version.

**Options:**

| Tool | Licence | Strengths |
|---|---|---|
| [MLflow Model Registry](https://mlflow.org/docs/latest/model-registry.html) | Apache-2.0 | Self-hosted; stage transitions; webhook events; native in Databricks |
| [W&B Model Registry / Artifacts](https://docs.wandb.ai/guides/models/) | Commercial | Integrated with W&B tracking; UI-first; lineage auto-wired |
| [Hugging Face Hub (private)](https://huggingface.co/docs/hub/index) | Commercial free tier | The best cross-team collaboration UX; strong for VLM / foundation-model use cases |
| [SageMaker Model Registry](https://docs.aws.amazon.com/sagemaker/latest/dg/model-registry.html) | AWS commercial | Native to SageMaker pipelines |
| [Vertex AI Model Registry](https://cloud.google.com/vertex-ai/docs/model-registry/introduction) | GCP commercial | Native to Vertex AI |
| [Neptune Model Registry](https://neptune.ai/product/model-registry) | Commercial | Companion to Neptune tracking |

**Decision rule.** Pick the one that composes with the tracking layer — the lineage between a registered model version and the training run that produced it should be a one-click trace, not a cross-reference between two tools. If the organisation runs on W&B, use W&B Model Registry. If on MLflow, use MLflow Model Registry. If on a cloud ML platform (SageMaker, Vertex, Azure ML), use the native registry unless there is a specific reason not to.

**Build only** the organisation-specific metadata schema: the required fields each registered model carries (Model Card URL, Datasheet URL, intended-use statement, ODD, residual-risk score, next-review date, named approver, deployment-target list). The tool stores the fields; the schema is the organisation's artefact.

**Common failure mode.** The registry exists but nobody uses it because the only path to deployment is a shell script that bypasses it. The registry is a shelfware. Chapter 02 roadmap work: **make the registry the only path to prod**, with the infra team as the owner of that constraint.

### 5. Inference serving

The inference-serving layer serves trained models to downstream consumers — in CV this spans server-side batch inference (for offline pipelines), server-side real-time inference (for API products), and the entire edge-deploy stack from [mod-109](../mod-109-cv-model-compression-and-edge-deployment/) for on-device deployment.

**Options (server-side):**

| Tool | Licence | Strengths |
|---|---|---|
| [NVIDIA Triton Inference Server](https://github.com/triton-inference-server/server) | BSD-3-Clause | Multi-framework (PyTorch / TensorRT / ONNX / Python / OpenVINO); batching + dynamic batching; GPU-first; the dominant open server |
| [Ray Serve](https://docs.ray.io/en/latest/serve/index.html) | Apache-2.0 | Python-native; good for composed pipelines + CPU / GPU heterogeneity |
| [TorchServe](https://pytorch.org/serve/) | Apache-2.0 | PyTorch-native; lighter than Triton |
| [KServe](https://kserve.github.io/website/) | Apache-2.0 | K8s-native; plays with the broader Kubeflow ecosystem |
| [BentoML](https://www.bentoml.com/) | Apache-2.0 | Pythonic packaging; multi-framework |
| [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo) | Apache-2.0 | Distributed-inference engine for very-large models; newer; worth watching |
| Hosted ([Modal](https://modal.com/), [Replicate](https://replicate.com/), [RunPod](https://www.runpod.io/)) | Commercial | Zero-ops inference for small teams |

**Options (edge — per [mod-109](../mod-109-cv-model-compression-and-edge-deployment/)):** [ONNX Runtime](https://onnxruntime.ai/), [TensorRT](https://developer.nvidia.com/tensorrt), [OpenVINO](https://docs.openvino.ai/), [Core ML](https://developer.apple.com/documentation/coreml), [LiteRT](https://ai.google.dev/edge/litert), [Qualcomm QNN SDK + AI Hub](https://qai-hub.qualcomm.com/), [NVIDIA DeepStream](https://developer.nvidia.com/deepstream-sdk) (video analytics).

**Decision rule.** Adopt. Server-side CV serving converges on [Triton](https://github.com/triton-inference-server/server) for GPU-backed inference and [Ray Serve](https://docs.ray.io/en/latest/serve/index.html) for pipeline-heavy workloads where the model is one step inside a Python graph. Edge inference is determined by the target device (per mod-109) and is almost never a build decision at this level — vendor SDKs dominate.

**Build only** the organisation's inference-contract layer: the API schema every served CV model exposes (input format, output format, uncertainty field, calibration version, model version, model-card URL in the response), the shared middleware for logging + feature-drift capture + authn / authz. This is the layer monitoring (next section) attaches to.

**Common failure mode.** Each product team builds its own server-side inference stack because the existing one "doesn't fit." Three years in, the organisation maintains four servers, four API schemas, four sets of client libraries. The staff engineer's job is to force the convergence on one server + one contract layer **even when** it means a less-than-optimal fit for one team.

### 6. Monitoring

Monitoring is the layer that catches the model's performance degradation **after** deployment: input-distribution drift, output-distribution drift, label-delay-adjusted accuracy drift, fairness-slice drift, latency / throughput regression. For CV this includes image-domain drift (acquisition-protocol changes, camera changes, scene-distribution changes) that is specific to the modality.

**Options:**

| Tool | Licence | Strengths |
|---|---|---|
| [Arize Phoenix](https://phoenix.arize.com/) | Elastic v2 OSS | OSS open-source tracing + evaluations; local or self-hosted; strong LLM focus but extendable to CV |
| [Arize AI](https://arize.com/) | Commercial | Hosted monitoring + evaluation platform |
| [Fiddler](https://www.fiddler.ai/) | Commercial | Monitoring + explainability; CV-aware embeddings drift |
| [Evidently](https://www.evidentlyai.com/) | Apache-2.0 + commercial | OSS Python library for drift + data-quality reports; strong for in-pipeline checks |
| [WhyLabs](https://whylabs.ai/) | Commercial + free tier | Lightweight streaming data-quality monitoring |
| [Datadog Model Monitoring](https://www.datadoghq.com/product/monitors/) / [Datadog LLM Observability](https://www.datadoghq.com/product/llm-observability/) | Commercial | For orgs already on Datadog |
| [Prometheus](https://prometheus.io/) + [Grafana](https://grafana.com/) | Apache-2.0 | DIY infra-metric monitoring; not ML-aware |

**Decision rule.** This is a layer where **building a thin adapter is often the right call** because the per-CV-use-case drift signal is modality-specific (HU histogram drift for medical CT, per-season NDVI drift for geospatial, lighting / scene drift for retail cameras — not a generic tabular-features drift). Adopt one of the OSS libraries ([Evidently](https://www.evidentlyai.com/) for in-pipeline checks, [Arize Phoenix](https://phoenix.arize.com/) for trace + eval infra) as the backbone; build the CV-specific drift signals on top; emit into whichever observability stack the organisation already runs on.

**The special role of monitoring at this layer.** Monitoring is the one layer that is **the input to the portfolio-scope risk register** (chapter 05). The register doesn't just list "model X is in prod" — it lists "model X is in prod, last reviewed 2026-09-15, current drift state green, next review 2026-12-15." The data that makes those fields live is in the monitoring tool. Choose it with that chain of custody in mind.

**Common failure mode.** Monitoring exists but is read by no one because nobody owns it. The staff engineer's job is to tie monitoring output to the risk-register cadence (chapter 05) so **someone is looking at it on a schedule**.

## The horizon — why 12 to 18 months

The roadmap horizon is **12–18 months** for three reasons:

1. **Hiring + migration cadence.** Replacing a platform layer takes 3–6 months of engineering time (migration + dual-run + cutover + decommission). A 6-month horizon is too short to land the platform change; a 24-month horizon is too long to defend against industry change.
2. **Research currency.** The field's major conferences ([CVPR](https://cvpr.thecvf.com/), [ICCV](https://iccv.thecvf.com/), [ECCV](https://eccv.ecva.net/), [NeurIPS](https://neurips.cc/), [ICLR](https://iclr.cc/)) run on roughly a 12-month cycle each. The 12-month roadmap aligns with one full pass of the conference calendar; the 18-month roadmap aligns with 1.5 passes and allows for the inevitable "new thing we didn't know about at the start of the year." Chapter 03 operationalises the paper-reading cadence that feeds the roadmap.
3. **Regulator + product timelines.** FDA 510(k) submissions take 6–12 months from submission to clearance (plus pre-submission work); EU AI Act conformity assessment runs on multi-month timelines; AV ODD expansions run quarterly. A 12–18-month roadmap aligns with one or two regulatory cycles — enough to plan the evidence package (via mod-110 / mod-111 / mod-108) and the required platform support.

Each roadmap row names (a) the end-state at 18 months, (b) the first-quarter milestone that makes it believable, and (c) the kill-switch — what measurable signal would cause the organisation to abandon this row and pivot.

## The roadmap row — the shape

A production CV-roadmap row has this shape:

```
Row ID:              R-2026-01-labelling
Platform layer:      Labelling
Current state:       Label Studio self-hosted (team A); Roboflow hosted (team B);
                     MONAI Label + 3D Slicer (team C, medical)
End-state (2027-09): Label Studio self-hosted as org primary;
                     MONAI Label + 3D Slicer for medical team C; retire Roboflow
                     for team B (migration owner: @alice; migration
                     completion target: 2027-03)
Build vs adopt:      Adopt Label Studio; build the integration adapter
                     (label → Datasheet-aware dataset store) that is org-shared
Named owner:         @staff-cv (this role) for the architecture; @alice (team B
                     lead) for the migration
First-quarter signal of progress: Team B's next shipping model is labelled in
                     Label Studio; integration adapter v0 lands in the shared
                     repo by 2026-03-15.
Kill-switch:         If Label Studio self-host becomes unmaintainable (security
                     team red flag, or org-scale breakage not fixed in <4 weeks),
                     consider switching to hosted tier of Humansignal or
                     migrating to CVAT.
Cross-links:         mod-107 chapter 03 (labelling-program discipline);
                     mod-111 chapter 02 (medical-imaging labelling specifics);
                     register row RR-2026-labelling-vendor-concentration.
```

The shape has six load-bearing pieces: current / end-state / build-vs-adopt / owner / signal of progress / kill-switch. The exercise is to author rows of this shape for one hypothetical CV organisation across all six platform layers.

## The shipping artefact — the roadmap document

A staff-altitude CV roadmap is a single document with:

1. **One-paragraph intent statement.** What the organisation is trying to achieve with its CV portfolio over the 12–18-month horizon. Written so the VP of Engineering and the product-lead both nod at it.
2. **Six platform-layer rows** of the shape above.
3. **A capacity-and-cost section** — projected compute spend (training + serving + edge-deploy fleet) across the 18 months, with the key drivers named and the dependency on infra decisions being made at the platform level by [`ai-infra-senior-architect`](../../../ai-infra-senior-architect-learning/) (peer, level 40) or the infra-team-lead.
4. **A risk-register tie-in** — three to five lines that explicitly say "this roadmap moves the following rows on the portfolio risk register (chapter 05) in the following directions."
5. **An escalation + boundary section** — what decisions the author is making vs. what decisions are deferred up (to `principal-ml-engineer`, to the VP) or sideways (to `staff-ml-engineer`, to `ai-infra-team-lead`). Explicit boundaries protect the roadmap from getting rejected because it quietly made a decision it didn't have the authority to make.
6. **Signatures / acknowledgement list.** The staff engineer signs; the engineering manager signs; the product lead acknowledges; the VP acknowledges. Missing signatures are a tell that the roadmap is not yet real.

The document is **a living artefact** — chapter 05 names the quarterly cadence where it is reviewed against the risk register; chapter 03 names the quarterly cadence where it is reviewed against paper-currency moves; chapter 04 names the briefing cadence where cross-audience versions of it are produced. It is the hub document the other chapters' artefacts link to.

## Summary

- The staff-altitude CV roadmap is a **12–18-month document** that answers the build-vs-adopt call across six CV platform layers: labelling, synthetic data, experiment tracking, model registry, inference serving, monitoring.
- The decision frame is a two-by-two (core vs non-core × table-stakes vs differentiator), not a binary; the staff engineer's job is to document the quadrant each layer sits in and defend the call.
- For most organisations: **labelling** adopts a dominant tool + builds vertical-specific integration; **synthetic data** adopts the dominant sim + builds the organisation's generative-pipeline policy; **tracking + registry** adopt the dominant tool and build a shared logging adapter; **inference serving** adopts [Triton](https://github.com/triton-inference-server/server) / [Ray Serve](https://docs.ray.io/en/latest/serve/index.html) and builds the shared API contract; **monitoring** adopts [Evidently](https://www.evidentlyai.com/) / [Arize Phoenix](https://phoenix.arize.com/) / similar and builds CV-specific drift signals.
- The roadmap-row shape is: current state, end-state at 18 months, build-vs-adopt call, named owner, first-quarter signal of progress, kill-switch, cross-links.
- The shipping artefact is the **roadmap document** — six rows, capacity section, risk-register tie-in, boundary section, signatures.
- Next chapter: research currency — the monthly paper-reading cadence that makes the roadmap defensible against the field's actual velocity.
