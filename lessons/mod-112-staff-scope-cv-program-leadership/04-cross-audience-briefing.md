# Cross-Audience Briefing — Product, Infra, Safety / Risk, Regulator, Executive

## Why this matters

A CV program at the organisational layer has **at least five distinct readers**, each with a different standard of evidence, a different time-budget, a different vocabulary, and a different signature authority. The staff CV engineer is **the single person responsible for translating the same body of work across all five** so none of them is handed a document written for someone else:

1. **Product.** A PM, a design lead, a product-engineering manager. Wants to know **what the model can and cannot do** at a feature level, what the user-facing roadmap unlocks, where the known failure modes are.
2. **Infra.** An infra-platform lead, [`ai-infra-senior-architect`](../../../ai-infra-senior-architect-learning/) (peer, level 40), [`ai-infra-mlops`](../../../ai-infra-mlops-learning/) (peer, level 25), [`ai-infra-performance`](../../../ai-infra-performance-learning/) (peer, level 30). Wants **capacity / latency / cost projections** and the dependencies on compute-capacity decisions already in flight.
3. **Safety / risk.** [`ai-risk-engineer`](../../../ai-risk-engineer-learning/) (peer, level 25), [`ai-infra-security`](../../../ai-infra-security-learning/) (level 35), [`ai-governance-analyst`](../../../ai-governance-analyst-learning/) (peer, level 15), internal legal. Wants **model card + residual-risk** per release, named mitigations, next-review date.
4. **Regulator.** FDA review division (medical), a notified body (EU MDR / AI Act), an ISO / UNECE auditor (AV), an insurance adjuster (industrial / security). Wants the **vertical evidence package** from [mod-110 chapter 08](../mod-110-perception-for-autonomous-systems/) and [mod-111 chapters 03, 07](../mod-111-cv-verticals-medical-geospatial-industrial/) in the audit-standard template, with provenance for every claim.
5. **Executive.** VP of Engineering, VP of Product, CTO, CEO, CFO, board. Wants a **one-page quarterly rollup** that connects the quarter's CV work to the company's business bets, with go / no-go asks named.

Writing the same document for all five and letting each reader skim to their section is a **failure pattern at staff altitude**. The cost is specific:

- A product memo written in regulator-language is unread by the PM; they ship against their own mental model instead of what the evidence supports.
- A regulator evidence package written in product-language gets rejected on provenance grounds and the submission adds a quarter.
- An executive one-pager written with infra-engineer detail is skimmed to the budget ask without the strategic context being internalised.

The staff-altitude practice is to author **one source of truth** (the CV roadmap + the model cards + the risk register + the paper-reading changelog from chapters 02, 03, 05) and **five derived briefings**, each cross-linked back to the source. This chapter walks each audience's template in enough depth to defend the shape.

## The source-of-truth hub

Before the derived briefings, the staff CV engineer owns the **hub document**: the set of underlying artefacts the briefings draw from. The hub is:

- **The roadmap document** (chapter 02 artefact).
- **The paper-reading changelog** (chapter 03 artefact, quarterly).
- **The Model Cards and Dataset Cards** for each production model (per [mod-108 chapter 08](../mod-108-cv-evaluation-robustness-and-safety/08-model-cards-dataset-cards-and-risk-register-handoff.md) + [mod-107 chapter 06](../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md)).
- **The portfolio-scope risk register** (chapter 05 artefact).
- **The regulatory evidence packages** (per mod-110 / mod-111 chapters).
- **The decision log** — the record of what architectural / platform decisions were made, by whom, when, on what evidence (an ADR-style [architecture decision records](https://adr.github.io/) log).

The derived briefings are **views over the hub**, not independent documents. The invariant is that every claim in a derived briefing has a one-click link to its source in the hub; the staff engineer's one-liner answer to "how do you know?" is always "the hub, page X."

## Audience 1 — Product

**The reader.** A PM with a 15-minute window at a sprint review, or a product-engineering manager during planning.

**The standard of evidence.** Can I ship this feature? What is the failure mode a user will see? What does the roadmap unlock next quarter?

**The artefact shape.** A **product-brief memo**, 2–3 pages:

1. **Capability inventory** (1 page). A table of the CV models in production, each with:
   - What the model does in a one-sentence capability statement ("detects a plate defect in a 1920×1080 image at 30 fps").
   - What it does NOT do (named failure modes, out-of-distribution scenarios — the Model Card's known-failure-mode section condensed to 3 bullets).
   - The accuracy / recall number a PM can quote externally (with its operating-point caveat — "92% recall at 1% false-positive rate" is quotable; "92% accuracy" without an operating point is not).
   - The next-quarter expected delta (if any).
2. **Roadmap moves affecting the product surface** (1 page). The chapter-02 roadmap rows that will change what users see. Framed in user-facing terms, not platform-layer terms — "late Q3: labelling backlog clears, enables the new-SKU recognition feature" not "late Q3: Label Studio adapter v1 lands."
3. **Risk + regulatory gates** (1 paragraph). Any product launch that is gated on regulatory evidence (e.g., "medical device cannot ship to EU market until Annex IV conformity complete; estimated Q4") called out so the PM is not surprised.
4. **The explicit boundary.** "This is the ML side; questions about UX design / copy / pricing go to @product-lead." Prevents the product memo from drifting into the PM's job.

**Common failure modes to avoid.**

- **Over-claiming.** "Our model is 92% accurate" without the operating point, the slice distribution, the inter-rater baseline. The PM externalises the claim; it comes back in customer promises the model can't keep. **Report with slices + CIs.** This is the mod-108 chapter 04 discipline, re-exposed to the PM audience.
- **Under-claiming.** Burying real improvements in caveats until the PM concludes the capability is immature. The staff engineer's job is to translate **precisely** what the model can do today — not to let honesty become false modesty.
- **Treating the PM like a peer engineer.** Don't paste tables of mAP + IoU + FID without translation. Translate into user-visible outcomes — "the detection miss rate on partially-occluded objects dropped from 1-in-12 to 1-in-30" is an mAP delta reframed for someone who ships to users.

## Audience 2 — Infra

**The reader.** [`ai-infra-senior-architect`](../../../ai-infra-senior-architect-learning/) (peer, level 40), [`ai-infra-mlops`](../../../ai-infra-mlops-learning/) (peer, level 25), [`ai-infra-performance`](../../../ai-infra-performance-learning/) (peer, level 30), platform engineering lead.

**The standard of evidence.** What capacity does this need? What are the latency / throughput / cost projections? What infra decisions are we dependent on?

**The artefact shape.** A **capacity-and-dependency brief**, 3–4 pages:

1. **Training-compute projection** (1 page). Table per training workload (per model-family × per quarter) with:
   - GPU-type + GPU-hours required.
   - Storage required (dataset size + checkpoint size).
   - Network I/O profile (for distributed training — handed off to [`training-pipeline-engineer`](../../../training-pipeline-engineer-learning/) (peer, level 25) for implementation detail).
   - Confidence interval ("we may need 2× if the dataset grows per the labelling roadmap row").
2. **Serving-compute projection** (1 page). Per production model × per deployment target:
   - QPS / batch size / latency SLO.
   - Per-request compute budget (ms × GPU-type).
   - Expected growth trajectory over 4 quarters.
   - Edge-deploy fleet size + per-device compute budget (per [mod-109](../mod-109-cv-model-compression-and-edge-deployment/) for the edge variants).
3. **Cost projection** (0.5 page). Dollars per quarter, split between training / serving / edge-deploy / storage / monitoring. Compare to current-run-rate, flag the step-changes.
4. **Dependencies on infra decisions in flight** (0.5–1 page). Explicit list of what the CV side needs the infra side to decide / land, with dates. Example:
   - "H100 capacity: we need 128 H100s by 2027-Q2 for the generative-vision training per roadmap row R-2027-02."
   - "Model-registry choice: we're aligned on MLflow self-hosted; the deployment of the self-hosted MLflow instance is on the infra-team Q1 plan — confirmation needed by 2026-12-15."
   - "Monitoring stack: Arize Phoenix integration; we need the cross-team logging-adapter contract signed by 2026-12-01 for the Q1 drift signal to be live on model X."
5. **Escalation notes.** Any ask that is outside this role's and `ai-infra-senior-architect`'s joint authority (requires VP sign-off) is flagged.

**Common failure modes to avoid.**

- **Vague capacity asks.** "We need more compute" is unactionable. "We need 128 H100-equivalents for 60 days starting 2027-Q1 to retrain the base VLM; the current-plan commit is 96 — we need the gap closed or the roadmap slips by 8 weeks" is actionable.
- **Latency SLOs stated without the input distribution.** A 50 ms p95 at 10 QPS is not a 50 ms p95 at 1000 QPS. The infra audience needs the load profile, not just the SLO.
- **Hidden dependencies on edge-deploy hardware.** If the roadmap bets on [Jetson Orin](https://developer.nvidia.com/embedded/jetson-orin) availability for Q3, name the dependency; don't leave the infra team to discover it in the quarter-start review.

## Audience 3 — Safety / Risk

**The reader.** [`ai-risk-engineer`](../../../ai-risk-engineer-learning/) (peer, level 25), [`ai-infra-security`](../../../ai-infra-security-learning/) (level 35), [`ai-governance-analyst`](../../../ai-governance-analyst-learning/) (peer, level 15), internal legal.

**The standard of evidence.** For each in-flight or in-production CV model: what is the inherent risk; what mitigations are in place; what residual risk remains; when is next review; who is the named owner.

**The artefact shape.** A **safety / residual-risk memo** composed of:

1. **The portfolio-scope risk register snapshot** (chapter 05). The current-state table of all production CV models, their risk-register rows, their next-review dates. Not a new document; a filter / view on the register.
2. **Model-card deltas since last review** (per model). For each model whose card changed since last review:
   - What changed.
   - Why (new eval slice, new failure mode discovered, new drift signal, retrained on new data).
   - What the new residual-risk level is.
   - Whether the change triggers a re-approval (per the risk engineer's approval schema).
3. **Incident log** (if applicable). Per [mod-108 chapter 08](../mod-108-cv-evaluation-robustness-and-safety/08-model-cards-dataset-cards-and-risk-register-handoff.md), any production incidents since last review, with RCA pointer.
4. **Adversarial / security posture** (0.5 page). The current state of adversarial-robustness testing per [mod-108 chapter 05](../mod-108-cv-evaluation-robustness-and-safety/) ([Foolbox](https://github.com/bethgelab/foolbox), [ART](https://github.com/Trusted-AI/adversarial-robustness-toolbox), grounded in [NIST AI 100-2 (2023)](https://doi.org/10.6028/NIST.AI.100-2e2023) + [MITRE ATLAS](https://atlas.mitre.org/)). Handoff to `ai-infra-security` for platform-scale posture.
5. **Open risk items + mitigation plan.** Items where the residual risk is above the organisation's acceptance threshold; the mitigation plan with date + owner.

**The core framing the staff CV engineer must defend.** Honest residual risk. The failure mode here is the staff engineer who **downplays** residual risk because "we have mitigations in place." The risk-engineer peer cannot aggregate the portfolio if the per-model inputs are shaded.

**Common failure modes to avoid.**

- **Soft-pedalling known failure modes.** If the face-recognition model has a documented per-demographic FMR disparity (per [mod-111 chapter 06](../mod-111-cv-verticals-medical-geospatial-industrial/)), the safety memo says so with the numbers. The risk engineer decides the acceptance; the CV engineer does not.
- **Mitigations without measurement.** "We added confidence thresholding as a mitigation" is uninteresting; "we added confidence thresholding at 0.82 which reduces the per-demographic FMR gap from X to Y at the operating point and reduces overall recall by Z" is a mitigation claim with evidence.
- **Missing next-review dates.** Every risk register row carries a next-review date. The failure pattern is the row that has been "next-review: TBD" for three quarters; the register becomes read-only and the mitigation drift is invisible.

## Audience 4 — Regulator

**The reader.** FDA review division for medical SaMD ([mod-111 chapter 03](../mod-111-cv-verticals-medical-geospatial-industrial/03-fda-samd-gmlp-pccp-ml-engineering-slice.md)); a notified body for EU MDR + EU AI Act ([mod-111 chapters 03 + 07](../mod-111-cv-verticals-medical-geospatial-industrial/)); an auditor for AV functional safety ([mod-110 chapter 08](../mod-110-perception-for-autonomous-systems/) for the ISO 26262 + SOTIF + UNECE WP.29 R157 slice).

**The standard of evidence.** The audit-standard template for the jurisdiction. Every claim traced to provenance. Every version pinned. Every protocol pre-specified.

**The artefact shape.** The vertical evidence package authored in mod-110 or mod-111 — the staff engineer does not re-author in chapter 04; chapter 04 is the **handoff**:

1. **The evidence-package index** (per [mod-111 chapter 03 exercise-02](../mod-111-cv-verticals-medical-geospatial-industrial/)'s index pattern). The one-page navigator that lets the regulatory-affairs lead (or notified-body reviewer, or ISO auditor) find any piece of evidence in one click.
2. **The explicit boundary statement.** "This package covers the ML-engineering slice. The clinical equivalence to predicate (for a 510(k)), the risk analysis under ISO 14971, the software lifecycle under IEC 62304, the labelling / IFU, and the quality-management system integration are the regulatory-affairs lead's, respectively." Per mod-111 chapter 03's attestations pattern.
3. **The signature line.** The staff CV engineer signs for **ML-correctness only**. The submission sign-off is the regulatory-affairs lead; the clinical sign-off is the clinical lead; the governance sign-off is the governance analyst.

**The crucial piece the staff engineer owns here.** The **chain-of-provenance integrity** from the Datasheet through the training run through the Model Card to the eval report to the monitoring plan. Every claim in the evidence package has a one-click trace to its source artefact. Failure here (claim in the Model Card not matching the metric in the eval report; ODD in the Datasheet not matching the ODD in the risk register) is **the single most common reason an ML evidence package gets bounced in a Q-Sub / pre-submission review**.

**The explicit scope of chapter 04 vs mod-110 / mod-111.** The vertical modules teach the evidence package's content. Chapter 04 teaches the **shipping shape** — index, provenance, boundary statement, signatures. The exercise composes a mini evidence-package index for the chosen audience.

## Audience 5 — Executive

**The reader.** VP Engineering, VP Product, CTO, CFO, CEO, board. A reader with 60–120 seconds of attention per quarter, not per document.

**The standard of evidence.** What did we invest in; what did we get for it; what do we need to decide this quarter.

**The artefact shape.** A **single-page quarterly rollup** with four sections:

1. **Headline (3 bullets).** Three sentences on what the quarter did for the business. Example style:
   - "Shipped the next-SKU recognition feature to production on 8 retail sites; recall improved 22% over the incumbent."
   - "Cleared the Q3 model-card refresh for all 11 production CV models on schedule."
   - "Grounded the Q4 generative-vision bet with a working probe; 1 engineer-week probe showed a 2.5× speed-up on the controllable-generation workflow; roadmap row R-2026-11 unblocked."
2. **Capability ledger (1 small table).** For each major CV capability, where it is on a 5-level maturity scale (concept → in-progress → shipping to pilot → shipping to production → mature). A table the executive can glance at in 15 seconds.
3. **Risk + spend posture (3 bullets).** Risk-register top-level state (how many models green / yellow / red); spend-vs-budget state; capacity-vs-plan state.
4. **Go / no-go asks (1–3 items, explicit).** What needs executive decision **this quarter**. Example:
   - "APPROVE: roadmap row R-2026-11 — allocate 128 H100-equivalents for the Q1 generative-vision training."
   - "DECIDE: whether to pursue the EU-market-entry path for the medical device (triggers a notified-body engagement; estimated 6-month submission; see regulator briefing for details)."

**The key constraint of the executive page.** One page. Not two. Not "one page plus appendix." The appendix is **the hub** that the executive drills into if they want, but it is not the artefact. The executive artefact is the page.

**Common failure modes to avoid.**

- **The engineer-page-with-trimmed-font.** Shrinking an infra brief to 10-point Arial to fit "an executive page." The content is still infra. Rewrite the content; don't just shrink the font.
- **No ask.** A rollup with no go / no-go question is a status report. Executives read status reports once; they read documents with decisions on them every time.
- **False precision.** "1,247,382 inference calls in Q3" is not executive-information; "~1.25 million inference calls, within 5% of plan" is.

## Composing across the five — the briefing-pack as a single artefact

The exercise (exercise-03) is to **compose all five briefings for one in-flight CV program**, cross-linked, with the hub-document explicit. The composition rule:

- Every number / claim in **any** briefing points to its source in the hub.
- The briefings do **not** disagree numerically. If the product memo says "92% recall" and the regulator package says "89.4% recall (95% CI 86–92%)", **the product memo is wrong**. Reconcile at the hub; propagate.
- Each briefing's audience + standard-of-evidence is named at the top so a reader reading somebody else's briefing by accident knows immediately.
- One **changelog page** across the pack — a bullet per briefing with "what changed since last version."
- One **boundary statement** per briefing — what this document covers, what it defers, where the deferred work lives.

The output is a folder with six files: one hub-index (`00_hub.md`) and five briefings (`01_product.md` through `05_executive.md`). An external reader (another staff engineer picking up the seat, an outside auditor, a VP from a sibling organisation) can land on any of the six and navigate.

## Summary

- The staff CV engineer owns **translation across five audiences** — product, infra, safety / risk, regulator, executive — each with a different standard-of-evidence, time-budget, and signature authority.
- The pattern is **one source-of-truth hub** (roadmap + model cards + risk register + decision log + paper-reading changelog) and **five derived briefings**, each cross-linked back.
- Audience-specific templates: product-brief memo (capability + roadmap + risk gates + boundary); infra capacity + dependency brief (training / serving / cost / dependencies); safety / residual-risk memo (register snapshot + model-card deltas + incident log + adversarial posture + open items); regulator evidence-package index (mod-110 / mod-111 handoff with boundary + signatures); executive one-pager (headline + ledger + risk + spend + explicit go / no-go asks).
- Every briefing names its boundary and defers cleanly to the peer roles that own the outside-ML work.
- Next chapter: the portfolio-scope CV model-risk register — the schema, the working toolset ([Weights & Biases](https://wandb.ai/) / [MLflow](https://mlflow.org/) / [Arize Phoenix](https://phoenix.arize.com/) / [Fiddler](https://www.fiddler.ai/) / [Evidently](https://www.evidentlyai.com/)), and the handoff contract to [`ai-risk-engineer`](../../../ai-risk-engineer-learning/) + [`ai-infra-security`](../../../ai-infra-security-learning/).
