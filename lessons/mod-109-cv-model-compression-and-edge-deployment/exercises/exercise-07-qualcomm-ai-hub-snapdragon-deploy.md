# exercise-07: Qualcomm AI Hub — Snapdragon Deployment

**Estimated effort:** 3 hours.

## Objective

Use [Qualcomm AI Hub](https://aihub.qualcomm.com/) to compile and profile a CV model for a **Snapdragon** target, inspect the Hexagon-NPU dispatch, and author a deployment recipe that a mobile-app engineer could integrate with. The exercise exercises [chapter 07](../07-qualcomm-ai-hub-qnn-hexagon.md).

AI Hub provides a hosted compile-and-real-device-profile service — you do not need to own a Snapdragon device. If you do, use it; otherwise use AI Hub's device lab.

## Prerequisites

- Chapter 07 of this module (and chapter 04's ONNX contract).
- An AI Hub account (free sign-up at [app.aihub.qualcomm.com](https://app.aihub.qualcomm.com/)).
- The `qai-hub` Python SDK installed; the `qai-hub-models` repo cloned for reference models.
- One CV model: the detector / classifier from exercise-01 is ideal. If the model is bespoke, be prepared for op-coverage issues; chapter 07 flags the HTP supported-op list.
- A calibration dataset (~500 representative images) if you plan to use AI Hub's int8 quantize step.

## Problem statement

### Part 1 — pick a target + path

Pick, concretely:

| Scenario | Target device | Runtime | Rationale |
|---|---|---|---|
| Android smartphone | Samsung Galaxy S24 (Snapdragon 8 Gen 3) | `qnn_context_binary` | On-device CV app, QNN native |
| Android handset, broad fleet | Google Pixel 8 Pro OR equivalent | `tflite` | Via LiteRT + QNN delegate; cross-vendor-ish fleet |
| XR / AR | Meta Quest 3 / Snapdragon XR2 Gen 2 (if listed) | `qnn_context_binary` | On-head latency is strict |
| Automotive | Snapdragon Ride (SA8295P if listed in AI Hub) | `qnn_context_binary` | Chapter 07 notes boundaries to [mod-110](../../mod-110-perception-for-autonomous-systems/) |
| Windows on ARM | Snapdragon X Elite reference device | `onnx` | Via ORT + QNN EP for Windows apps |

Pin the device + runtime.

### Part 2 — compile, profile, inference

Produce `aihub_pipeline.py`:

```python
import qai_hub as hub
import torch

model = load_model_fp32().eval()
example = torch.randn(1, 3, 640, 640)   # or your model's input
traced = torch.jit.trace(model, example)

device = hub.Device("Samsung Galaxy S24 (Snapdragon 8 Gen 3)")   # exact name per AI Hub device list

compile_job = hub.submit_compile_job(
    model=traced,
    device=device,
    input_specs={"image": (1, 3, 640, 640)},
    options=" ".join([
        "--target_runtime qnn_context_binary",
        "--quantize_full_type int8",          # omit if your model is already Q/DQ-decorated
        "--num_calibration_samples 500",
    ]),
    calibration_data={"image": calibration_tensors},
)
compiled = compile_job.get_target_model()

profile_job = hub.submit_profile_job(model=compiled, device=device)
profile_data = profile_job.download_profile()           # the per-op profile
inference_job = hub.submit_inference_job(
    model=compiled, device=device, inputs={"image": [example.numpy()]}
)
device_outputs = inference_job.download_output_data()
```

Save:

- Compile-job URL / ID.
- Profile report (CSV / JSON): per-op latency, dispatch target (HTP vs CPU vs GPU), memory.
- Inference outputs — the real-device numerical result to compare against your host PyTorch reference.

### Part 3 — numerical validation

Produce `validate_device_vs_host.py`:

- 100 inputs → host PyTorch FP32 outputs.
- Same 100 inputs → AI Hub inference-job outputs on-device.
- For classification: top-1 agreement rate (should be > 97% at well-quantized int8).
- For detection: IoU-matched box agreement rate + class-confidence delta.
- Fail if agreement falls below your pre-committed budget.

### Part 4 — HTP-dispatch analysis

From the profile report, produce `dispatch_analysis.md`:

- A table of per-op latency sorted descending.
- A column indicating NPU / CPU / GPU dispatch.
- A bar chart: % of total latency on each dispatch target.
- Identify **CPU-fallback ops** and explain why each fell off the NPU (unsupported op, dynamic shape, data-type mismatch). If > 10% of latency is on CPU, note it as a design warning.
- If any op is listed as CPU-only, propose either (a) an architectural rework, (b) an AIMET pass to mitigate, or (c) a request to the `ai-infra-performance` peer for a custom HTP kernel (noting that this is heavyweight — most models should prefer (a) or (b)).

### Part 5 — AIMET (optional but recommended)

If the host-vs-device accuracy gap exceeds your budget, produce an AIMET recipe in `aimet_recipe.yaml`:

- CLE (Cross-Layer Equalization).
- Bias Correction.
- AdaRound.
- (Only if still off) QAT with range-learning.

Do not execute the full AIMET pipeline unless your schedule allows; a defended recipe handed to the training-pipeline-engineer peer is the deliverable.

### Part 6 — deployment memo

A `snapdragon_memo.md`:

- Target device + runtime + user-facing latency SLA.
- Accuracy table — host FP32 baseline, host int8, on-device int8, with per-slice decomposition.
- Latency table — profile-job numbers at thermal steady state (AI Hub reports a *first-run* profile; run multiple profile jobs or note the limitation).
- HTP-dispatch analysis summary.
- Shipping decision — `qnn_context_binary` vs `tflite` vs `onnx` for this target, with the specific "why not the alternative" one-liner.
- Integration note for the Android / Windows / XR app engineer: what SDK they import, what the model expects as input, what the model returns.
- Handoffs: `ai-infra-performance` for any requested HTP kernel; `fine-tuning-engineer` only if the model is a generative / VLM-adjacent asset.
- Explicit note: **model licensing**. If the model was pulled from Qualcomm AI Hub Models, cite the license; if from `timm` / Ultralytics / Meta / HF, cite theirs. Snapdragon XR / automotive deployments often have stricter licensing requirements than general Android apps.

## Requirements

1. **A successful compile job** on at least one AI Hub device.
2. **A profile report** downloaded and attached.
3. **An inference job** run on-device with outputs reproducible against the host reference.
4. **The numerical-validation test** from part 3 passing or failing with a documented gap.
5. **HTP dispatch analysis** — explicit `% on NPU / CPU / GPU` per the profile report.
6. **A deployment memo** that defends the runtime choice and names the integration surface for an app engineer.
7. **Licensing note** per the model's origin.
8. **No fabricated on-device numbers** — if a compile job failed, document the error and the rework path rather than paper over it.

## Starter guidance

- The hardest part is usually model-op coverage. If your model was an ONNX export with `GridSample`, `NonMaxSuppression`, or an exotic attention op, the compile step will fail early. [`qai-hub-models`](https://github.com/quic/ai-hub-models) is the canonical reference for *what works* — look there for your task family (detection / classification / segmentation) and adopt the known-working architecture if your bespoke one fails.
- For the first pass, skip `--quantize_full_type int8` and verify the FP16 pipeline runs end-to-end; then add quantization.
- AI Hub's device lab has quotas and queue times; plan for the compile → profile → inference loop to take minutes, not seconds.
- The profile report is the single most valuable artefact. Spend time reading it; nearly every edge-deployment debugging story starts with "most of the time is on CPU on this one op".
- The `--quantize_io int8` flag quantizes the graph's inputs and outputs too, which can save copy overhead on-device; worth trying.
- If your target is the Android NNAPI / cross-vendor path rather than Snapdragon-specific, prefer the `tflite` target runtime; QNN native is only worth the specificity when the deployment is Qualcomm-dominant.

## Acceptance criteria

A reviewer can:

1. Clone the exercise repo and run `aihub_pipeline.py` with their own AI Hub credentials; see the compile / profile / inference jobs run.
2. Download the profile report and match it to `dispatch_analysis.md`.
3. Run `validate_device_vs_host.py` and see the host-vs-device agreement numbers.
4. Open `snapdragon_memo.md` and understand what an Android / XR / Windows engineer would import.
5. Find the explicit licensing note.

## Stretch goals

- **AIMET end-to-end**: run CLE + Bias Correction + AdaRound locally (CPU-only AIMET install is cheap); re-submit the AIMET-processed model to AI Hub; measure the host-vs-device accuracy improvement.
- **Second device**: compile for a lower-tier Snapdragon (8 Gen 1 or 7 Gen 1 if in the AI Hub lab); compare latency / dispatch. Document the generation gap.
- **QNN delegate under LiteRT**: produce a `.tflite` artefact targeting the same device with the QNN delegate; compare its latency and NPU utilisation to native QNN. Argue which to ship.
- **XR-specific**: pick Snapdragon XR2 Gen 2 as the device; report per-frame latency vs the 72 Hz / 90 Hz / 120 Hz target. Acknowledge the thermal envelope of a head-worn device.
- **Sustained-load thermal measurement**: on a real device, run the model at a stated FPS for 10 minutes; report the latency after thermal equilibrium vs cold start. AI Hub cannot measure this; you need the device.
- **Energy**: measure mJ per inference on a real device (via adb battery dumping or a Monsoon power monitor).
