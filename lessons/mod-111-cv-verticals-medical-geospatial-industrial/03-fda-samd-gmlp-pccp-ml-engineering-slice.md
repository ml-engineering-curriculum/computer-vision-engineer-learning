# FDA SaMD + GMLP + PCCP — The ML-Engineering Evidence Slice

## Why this matters

A medical-imaging model that works and is unshippable is a far more common failure than one that does not work. The reason is almost always the evidence package: the model is trained on a cohort whose composition is undocumented, with labelling whose inter-rater agreement is unknown, validated on a split that leaks, lacks a change-control plan for the retraining the team has already scheduled, and arrives at the regulatory-affairs lead as a `model.pt` + a Jupyter notebook. The submission is rejected; the project absorbs six months.

The job of the staff CV engineer in a regulated vertical is to make this outcome impossible by **authoring an ML-engineering evidence slice that the regulatory-affairs lead can consume without re-authoring**. The slice has a specific shape:

1. **A SaMD risk categorisation** that the submission type (510(k), De Novo, PMA) fits into.
2. **A mapping from each of the ten [Good Machine Learning Practice (GMLP)](https://www.fda.gov/medical-devices/software-medical-device-samd/good-machine-learning-practice-medical-device-development-guiding-principles) guiding principles to the evidence that discharges it.**
3. **A [Predetermined Change Control Plan (PCCP)](https://www.fda.gov/medical-devices/software-medical-device-samd/predetermined-change-control-plans-machine-learning-enabled-device-software-functions)** declaring the modifications the device may undergo post-market without a new submission, with the Modification Protocol that supports them.
4. **The ML-engineering sub-folder of the technical dossier** — training-data Datasheet, validation protocol, per-slice performance report, fairness report, Model Card, compressed-model accuracy delta, software-lifecycle documentation, SBOM.

This chapter walks each of the four, and names the dividing line between what the CV engineer authors (this role's artefacts) and what the regulatory-affairs lead authors (the submission).

The chapter is US-focused because the FDA pathway is the most ML-specific and most documented; the equivalent EU MDR / UK MHRA / Health Canada / PMDA frames are cited where they diverge. The ML-engineering evidence slice is largely transferable across jurisdictions.

## SaMD and the risk categorisation

[Software as a Medical Device (SaMD)](https://www.fda.gov/medical-devices/digital-health-center-excellence/software-medical-device-samd) is the FDA-adopted [IMDRF](https://www.imdrf.org/documents/software-medical-device-samd-key-definitions) term for software that performs a medical function without being part of a hardware medical device. The vast majority of medical-imaging ML is SaMD.

The [IMDRF SaMD risk categorisation framework](https://www.imdrf.org/documents/software-medical-device-samd-possible-framework-risk-categorization-and-corresponding-considerations) defines risk by crossing two axes:

| Significance of information provided × State of the healthcare condition | Non-serious | Serious | Critical |
|---|---|---|---|
| **Informs clinical management** | I | I | II |
| **Drives clinical management** | I | II | III |
| **Treats or diagnoses** | II | III | IV |

The categories I-IV map to risk. For FDA translation:

- **IMDRF category I** ≈ FDA Class I SaMD — lowest risk; most 510(k)-exempt paths live here. Example: a workflow-triage tool that merely flags images for faster review without changing diagnosis.
- **IMDRF category II–III** ≈ FDA Class II SaMD — moderate risk; **most ML imaging devices** sit here; 510(k) is the typical pathway. Example: a computer-aided-detection (CADe) tool for lung nodules; an image-reconstruction accelerator; a quantification tool.
- **IMDRF category IV** ≈ FDA Class III SaMD — highest risk; **PMA (Premarket Approval)** is the pathway. Example: a device that drives therapy autonomously, a radiotherapy-planning algorithm whose output is applied without reader review.

### FDA submission pathways

- **[510(k)](https://www.fda.gov/medical-devices/premarket-submissions-selecting-and-preparing-correct-submission/premarket-notification-510k)** — demonstrate substantial equivalence to a legally-marketed predicate device. Most 2024 radiology-AI clearances go this route. Needs a predicate; needs the equivalence argument; a reader study is often required but a full PMA-scale clinical trial usually is not.
- **[De Novo](https://www.fda.gov/medical-devices/premarket-submissions-selecting-and-preparing-correct-submission/de-novo-classification-request)** — for novel moderate-risk devices with no suitable predicate. Slower than 510(k); establishes a new device-type classification.
- **[PMA](https://www.fda.gov/medical-devices/premarket-submissions-selecting-and-preparing-correct-submission/premarket-approval-pma)** — Class III. Pivotal clinical trial-level evidence required.
- **[Breakthrough Device Designation](https://www.fda.gov/medical-devices/how-study-and-market-your-device/breakthrough-devices-program)** — accelerated review for devices meeting unmet-need criteria; adjunct to any of the above.
- **[Q-Submission](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/requests-feedback-and-meetings-medical-device-submissions-q-submission-program)** — a pre-submission to request FDA feedback before the formal submission. Non-binding, free, strongly recommended for any ML device. The CV engineer's evidence slice is the pre-read.

The pathway choice is a regulatory-affairs lead decision; the CV engineer should know the category so the evidence slice matches it. An over-engineered evidence slice for a Class II workflow tool wastes the team's time; an under-engineered slice for a Class II CADe gets the submission bounced.

### FDA AI/ML-enabled device marketing authorizations list

The FDA maintains a public [list of AI/ML-enabled medical devices](https://www.fda.gov/medical-devices/software-medical-device-samd/artificial-intelligence-and-machine-learning-aiml-enabled-medical-devices) with cleared / approved status. The practical CV-engineering use: **find three cleared devices in your target indication, read their [510(k) summaries](https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfPMN/pmn.cfm), and match the shape of the evidence**. The summaries are sparse but they name the validation cohort size, performance numbers, predicate, and labelling claims — enough to orient the submission plan.

## The Good Machine Learning Practice (GMLP) guiding principles

In October 2021, the FDA, Health Canada, and MHRA jointly published the [Good Machine Learning Practice for Medical Device Development: Guiding Principles](https://www.fda.gov/medical-devices/software-medical-device-samd/good-machine-learning-practice-medical-device-development-guiding-principles). The document is short — **ten principles, two pages** — and is the cross-jurisdictional reference for what ML engineering practice regulators expect. The CV engineer's evidence slice **maps each GMLP principle to concrete evidence**.

The ten principles and the mod-111 / mod-108 / mod-107 / mod-109 artefact that discharges each:

| # | GMLP principle | Evidence artefact | Source module |
|---|---|---|---|
| 1 | Multi-disciplinary expertise is leveraged throughout the TPLC | Team roster + review log; clinical reader team composition | Chapter 02 reader-adjudication protocol |
| 2 | Good software engineering + security practices are implemented | Software-lifecycle doc (IEC 62304-mapped); SBOM; secret / vuln scan reports | Software team + `ai-infra-security` peer |
| 3 | Clinical-study participants and datasets represent the intended population | Datasheet with demographic + scanner + site composition; gap analysis vs ODD | [mod-107 chapter 06](../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md) |
| 4 | Training datasets are independent of test sets | Patient-level + site-level split documentation; leakage audit | Chapter 02 validation discipline |
| 5 | Selected reference datasets are based on best available methods | Ground-truth protocol; adjudication protocol; IRR metrics | Chapter 02 reader-adjudication + [mod-107 chapter 03](../mod-107-cv-data-engineering-and-synthetic-data/03-labelling-program-and-ontology-governance.md) |
| 6 | Model design is tailored to data + intended use | Architecture rationale; nnU-Net fingerprint or custom-architecture justification; input / output spec | Chapter 02 nnU-Net + MONAI |
| 7 | Focus on performance of the human–AI team | Reader-plus-AI study results if applicable; UI integration evidence | Clinical team |
| 8 | Testing demonstrates device performance in clinically relevant conditions | External-site validation report; per-subgroup + per-scanner + per-protocol slices with CIs; corruption robustness | [mod-108 chapters 04 + 05](../mod-108-cv-evaluation-robustness-and-safety/) |
| 9 | Users are provided clear, essential information | Instructions-for-Use (IFU); Model Card accessible to the clinical user; failure-mode catalogue | [mod-108 chapter 08](../mod-108-cv-evaluation-robustness-and-safety/08-model-cards-dataset-cards-and-risk-register-handoff.md) |
| 10 | Deployed models are monitored for performance and re-training risks are managed | Monitoring plan; performance drift triggers; PCCP; audit trail | This chapter PCCP section + [mod-108 chapter 08](../mod-108-cv-evaluation-robustness-and-safety/08-model-cards-dataset-cards-and-risk-register-handoff.md) |

The evidence slice has **ten corresponding sections**. The regulatory-affairs lead reads the mapping, lifts the artefacts into the submission's software + clinical sections, and writes the submission narrative on top. The CV engineer does not write the narrative; the CV engineer **produces the evidence the narrative can rely on**.

## Predetermined Change Control Plans (PCCP)

[21st Century Cures Act](https://www.congress.gov/bill/114th-congress/house-bill/34) directed the FDA to clarify the regulation of ML-enabled devices, where the expected pattern is **continuous learning after market authorization** — the training set grows, the model is retrained, performance drifts. Traditional pre-market review requires each material modification to be re-submitted; for an ML device that retrains quarterly this is unworkable.

The [PCCP final guidance (December 2024)](https://www.fda.gov/media/173244/download) formalises the escape: the manufacturer pre-declares, in the original submission, **what modifications the device may undergo post-market without a new submission** and **the protocol for making those modifications**. The authorised PCCP is part of the device's cleared or approved status.

### What a PCCP contains

Three load-bearing sections:

1. **Description of Modifications** — the specific pre-planned modifications. Each modification must be:
   - Specific (parameterised): "retrain on a dataset that adds up to X additional cases from Y new imaging sites using Z protocol."
   - Bounded: not "improve the model"; concrete.
   - Verifiable: a measurable completion criterion.
2. **Modification Protocol** — how each modification will be developed, verified, validated, and deployed:
   - Data-management practices for the new data (what populations, scanner vendors, how labelled, how adjudicated).
   - Re-training methodology (hyperparameters frozen? what is allowed to change?).
   - Performance-evaluation methodology — exactly what tests, exactly what thresholds, exactly what statistical plan.
   - Update procedures — how the update ships, how it is version-controlled, how users / clinicians are notified.
3. **Impact Assessment** — a risk analysis per modification: what could go wrong, what mitigations are in place, how the original intended-use + risk-benefit remain valid.

### What the CV engineer authors in the PCCP

Specifically:

- The **scope of allowed changes** — the parameters that may change (dataset composition, retraining hyperparameters, preprocessing within a defined envelope, architecture within a defined envelope) and the parameters that may not (intended use, output format, UI, regulatory labelling).
- The **retraining protocol**: deterministic retraining script; the data-ingestion filter (what new data enters the pool); the training-run SHA; the frozen-eval-set definition.
- The **pre-release eval suite** — the exact set of tests a retrained model must pass before fleet rollout. At least: overall-performance delta ≤ X on the original test set; per-slice-performance delta ≤ Y on every subgroup slice; new-site-performance ≥ Z if the PCCP covers expansion; no new failure modes in a declared adversarial set.
- The **rollback plan**: how the fleet rolls back; what triggers it; who approves; which model version is the previous "last known good."
- The **change-control registry entry** — a signed, reproducible model-registry entry per [mod-107 chapter 06](../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md) that is the authoritative post-release record of what shipped when.

### What a regulatory-affairs lead authors in the PCCP

- The **narrative justification** for why the planned modifications remain within the cleared intended-use and risk-benefit.
- The **impact assessment on labelling** — do IFU changes propagate? how are users notified?
- The **regulatory cross-references** — ISO 14971 risk-management linkage, IEC 62304 lifecycle linkage, post-market surveillance tie-in.
- The **FDA interaction** — pre-submission engagement on PCCP scope, feedback incorporation, formal filing.

### The PCCP's practical shape

The staff-altitude realisation: the PCCP's quality is proportional to the quality of the retraining automation. **A hand-ad-hoc retraining process cannot be defended as a PCCP**; a scripted, parameterised, reproducible retraining pipeline with a pinned eval suite can. The evidence slice is the output; the pipeline is the input, and the pipeline is the mod-107 + mod-108 + mod-109 discipline composed.

## The ML-engineering evidence folder — what to actually ship

The physical artefact is a folder with the structure:

```
ml-engineering-evidence/
├── 00_index.md                     # one-page nav for the RA lead
├── 01_samd_categorisation.md       # category + pathway + predicate (if 510(k))
├── 02_gmlp_mapping.md               # 10 principles × evidence pointer
├── 03_pccp/
│   ├── modifications.md             # scope of allowed changes
│   ├── modification_protocol.md     # retraining / eval / rollout / rollback
│   └── impact_assessment.md
├── 04_datasets/
│   ├── datasheet_training.md        # per mod-107 chapter 06 template
│   ├── datasheet_internal_validation.md
│   ├── datasheet_external_validation.md
│   └── provenance_and_versioning.md  # DVC / FiftyOne entries
├── 05_labelling_and_adjudication/
│   ├── reader_protocol.md           # who, how, blinding, adjudication rule
│   ├── inter_rater_reliability.md   # Dice / κ / ICC tables
│   └── ground_truth_definition.md
├── 06_model/
│   ├── model_card.md                # per mod-108 chapter 08 template
│   ├── architecture_rationale.md    # nnU-Net fingerprint + justification OR custom
│   ├── training_recipe.md            # reproducible script + commit SHAs
│   └── monai_bundle/                # if MONAI Bundle is the shipping format
├── 07_eval/
│   ├── primary_metric_report.md     # overall perf + bootstrap CIs
│   ├── per_slice_report.md          # per-subgroup + per-scanner + per-site
│   ├── robustness_report.md          # mod-108 chapter 05 corruption suite
│   ├── fairness_report.md            # mod-108 chapter 07 per-demographic
│   └── external_site_report.md       # the single most load-bearing document
├── 08_deployment/
│   ├── compressed_model_card.md     # mod-109 chapter 02 FP32→INT8 delta
│   ├── sbom.json                     # software bill of materials
│   └── software_lifecycle_doc.md    # IEC 62304 lifecycle mapping
├── 09_monitoring/
│   ├── monitoring_plan.md           # signals + thresholds + ownership
│   ├── drift_response_plan.md       # what triggers a retraining
│   └── rollback_plan.md
└── 10_handoff/
    ├── known_failure_modes.md       # the catalogue
    ├── open_items_for_ra.md         # what the RA lead needs from CV still
    └── attestations.md               # ML engineer's signature + deferrals
```

Each file is a specific mod-107 / mod-108 / mod-109 artefact contextualised for the SaMD submission; none is novel for a reader who has walked those modules. The exercise is the composition + the indexing.

### `00_index.md` is the acceptance test

A reviewer or the RA lead opens `00_index.md`, finds the pathway (510(k) / De Novo / PMA), finds the GMLP mapping, picks any GMLP principle, follows the pointer, reads the evidence, trusts the artefact, closes it. If this does not work in a 15-minute read, the index needs work.

### The attestations file is the signature line

The CV engineer **attests to ML-engineering correctness** — the training ran as described, the eval ran as described, the metric tables reflect actual measurements, the known-failure-mode catalogue is honest. The CV engineer does **not** attest to:

- The clinical equivalence to the predicate.
- The sufficiency of the evidence for the regulatory pathway.
- The completeness of the risk analysis per ISO 14971.
- The IEC 62304 software-lifecycle conformance.
- The labelling and IFU correctness.
- The safety-case sign-off.

Those live with the regulatory-affairs lead, the clinical lead, the quality-management-system (QMS) team, and the notified body / FDA reviewer.

## The adjacent regulatory standards — know enough to cite

The FDA + GMLP + PCCP triad does not float. It sits inside a stack of standards that the regulatory submission references and that the CV engineer should know enough to cite from.

| Standard | Scope | CV-engineer involvement |
|---|---|---|
| [ISO 13485](https://www.iso.org/standard/59752.html) | Medical device QMS | The QMS team owns; the CV engineer's artefacts land inside it |
| [ISO 14971](https://www.iso.org/standard/72704.html) | Medical device risk management | RA lead owns; ML failure modes are inputs |
| [IEC 62304](https://www.iso.org/standard/38421.html) | Medical device software lifecycle | Software team owns; the ML component maps to a software unit |
| [IEC 82304-1](https://www.iso.org/standard/59543.html) | Health software product safety | Software team owns |
| [ISO 14155](https://www.iso.org/standard/71690.html) | Clinical investigation of medical devices | Clinical team owns |
| [ISO 15189](https://www.iso.org/standard/76677.html) | Medical labs | Laboratory-integrated ML only |
| [IEC 62366-1](https://www.iso.org/standard/63179.html) | Usability engineering | UX team owns |
| [ISO 20387](https://www.iso.org/standard/67888.html) | Biobanking | For tissue-sample biobanks |
| [AAMI CR34971:2023](https://webstore.ansi.org/preview-pages/AAMI/preview_AAMI+CR34971-2023.pdf) | Application of ISO 14971 to AI/ML-enabled medical devices | Key CV-engineer input — ML-specific risk framework |
| [BS/AAMI 34971](https://www.bsigroup.com/en-GB/products-and-services/standards/bs-aami-34971-2023-application-of-iso-14971-to-machine-learning-in-artificial-intelligence-guide/) | AI/ML risk management guide | Same |

AAMI CR34971 is the one to read — it translates ISO 14971 risk management specifically to ML devices, with ML-failure-mode taxonomies. The staff-altitude practice is to cite CR34971 when discussing ML-specific risk with the RA lead / RM team.

### EU / UK / Canada / Japan equivalents

- **EU**: [MDR 2017/745](https://eur-lex.europa.eu/eli/reg/2017/745/oj) for medical devices; class I / IIa / IIb / III with notified-body routes for IIa+; [MDCG 2019-11](https://health.ec.europa.eu/system/files/2019-10/md_mdcg_2019_11_guidance_qualification_classification_software_en_0.pdf) for software qualification. [EU AI Act](https://eur-lex.europa.eu/eli/reg/2024/1689/oj) layered on top — most medical AI is high-risk under Annex III + Article 6.
- **UK**: [MHRA UKCA](https://www.gov.uk/government/organisations/medicines-and-healthcare-products-regulatory-agency) post-Brexit; [MHRA Software and AI as a Medical Device Change Programme](https://www.gov.uk/government/publications/software-and-artificial-intelligence-ai-as-a-medical-device/software-and-artificial-intelligence-ai-as-a-medical-device) — formally aligned with GMLP.
- **Canada**: [Health Canada Medical Devices Regulations](https://laws-lois.justice.gc.ca/eng/regulations/sor-98-282/); co-authored GMLP.
- **Japan**: [PMDA](https://www.pmda.go.jp/english/) — the AI-SaMD guidance is being developed; several products are cleared through the existing IVD / SaMD pathway.

The ML-engineering evidence slice is **largely transferable across jurisdictions** — the Datasheet, the per-slice eval, the per-subgroup fairness, the Model Card, the PCCP concept (where supported) all re-use. What changes is the submission wrapper, which is the RA lead's authored part.

## Working examples — read these before writing your evidence slice

The 510(k) summaries of cleared ML radiology devices are the fastest way to internalise the shape of the evidence that actually clears. Short list of consistently cited examples (public summaries available via the FDA's [AI/ML-enabled devices list](https://www.fda.gov/medical-devices/software-medical-device-samd/artificial-intelligence-and-machine-learning-aiml-enabled-medical-devices)):

- **[Aidoc](https://www.aidoc.com/)** — triage-and-notification for head CT ICH, pulmonary embolism; many 510(k) clearances; concise reader-study summaries.
- **[Viz.ai](https://www.viz.ai/)** — large-vessel-occlusion detection for stroke; De Novo for LVO-detection category.
- **[Zebra Medical / Nanox AI](https://www.nanox.vision/)** — bone-density + coronary-calcium + liver-lesion CT quantification.
- **[Paige.AI](https://paige.ai/)** — digital pathology (first AI-based pathology De Novo, prostate cancer).
- **[iCAD](https://www.icadmed.com/)** — mammography CADe + CADx; long regulatory history.
- **[QuantIB](https://www.quantib.com/)** / **[QUIBIM](https://quibim.com/)** — quantitative-imaging tools (prostate, brain, lung).

Pick two devices in your indication, read their 510(k) summaries, note the validation cohort size + composition + performance numbers + predicate choice. That's the evidence bar.

## The dividing line, said plainly

The CV engineer **authors the evidence slice**. The regulatory-affairs lead **authors the submission**. The clinical lead **authors the clinical investigation**. The QMS team **owns the quality management system**. The software team **owns the IEC 62304 lifecycle**. The notified body / FDA review division **clears the device**.

The failure pattern is for the CV engineer to drift into any of those adjacent roles out of urgency or ambition. The result is usually that the drifting work is weaker than the dedicated owner would do, and the evidence-slice work the CV engineer is actually uniquely positioned to do is under-produced.

The best staff-altitude artefact a CV engineer in a medical-imaging org produces is the **ten-file evidence folder + `00_index.md` + attestations.md + signed PCCP**. Nothing else. Let the RA lead and the clinical lead do their jobs.

## Summary

- Medical-imaging ML ships into a regulatory submission (510(k) / De Novo / PMA under the FDA; MDR + notified body in EU; UKCA + MHRA in UK; parallel frameworks elsewhere). The CV engineer authors the **ML-engineering evidence slice**; the regulatory-affairs lead authors the submission.
- SaMD risk categorisation (IMDRF I–IV; FDA I–III) is set first; the pathway choice follows; the evidence-slice depth matches the pathway.
- The **GMLP ten guiding principles** are the cross-jurisdictional reference for what ML practice regulators expect; the evidence slice maps each principle to an artefact from mod-107 / mod-108 / mod-109 + chapter 02 of this module.
- A **PCCP** is the pre-declared set of post-market modifications a device may undergo without re-submission, with a Modification Protocol defining data, retraining, eval, rollout, and rollback. The quality of the PCCP is proportional to the quality of the retraining automation.
- The physical artefact is a ten-section folder: SaMD categorisation, GMLP mapping, PCCP, datasets, labelling, model, eval, deployment, monitoring, handoff. The `00_index.md` is the acceptance test.
- The CV engineer attests to **ML-engineering correctness only**; clinical equivalence, regulatory sufficiency, risk-analysis completeness, lifecycle conformance, and safety-case sign-off live with their owners.
- Next chapter: the geospatial / remote-sensing vertical — Sentinel-2, Landsat, Maxar, Planet; multispectral / hyperspectral; orthorectification + multi-date alignment; change detection; super-resolution.
