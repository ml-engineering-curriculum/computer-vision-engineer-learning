# exercise-04: Vertical Breadth and Regulatory Shape Map

**Estimated effort:** 1 hour.

## Objective

Pick one row from chapter 06's vertical-breadth table and produce a one-page "shape map" that an incoming CV Engineer could use to orient in that vertical within a day. The shape map names the rulebook, the deployment surface, the evidence package, the handoff posture, and the peer owners who live next to the ML-engineering slice the CV Engineer carries.

## Prerequisites

- Chapter 06 of this module ([`../06-vertical-breadth-and-regulatory-shape.md`](../06-vertical-breadth-and-regulatory-shape.md)).
- The regulatory references in [`../resources.md`](../resources.md) — at least the rulebook for your chosen vertical.
- Chapters 01 and 04 of this module for the peer-owner language and the handoff-contract vocabulary.

## Problem statement

Pick exactly one vertical from the chapter-06 table:

- Autonomous vehicles
- Robotics
- AR / VR / XR
- Defense / geospatial / remote sensing
- Medical imaging
- Industrial / retail / security

Produce a one-page shape map (≤ 1,000 words, Markdown preferred) that answers each of the following in 2–4 sentences:

1. **Rulebook.** Which standards / regulations materially bend the engineering? Cite them by name with a link to the authoritative source (ISO document page, FDA guidance page, EU AI Act article, NIST programme page). Not Wikipedia — the authoritative source.
2. **Deployment surface.** What compute runs where? Cloud / on-device / air-gapped edge / hospital on-prem / all-of-the-above. What hardware families, what latency budget, what connectivity assumption?
3. **Sensor + data posture.** What sensors (or data modalities) are canonical? What are the dominant benchmark datasets (nuScenes / Waymo for AV, BraTS / KiTS / BTCV for medical, Sentinel-2 / Planet / Maxar for geospatial, ImageNet / COCO baseline for most retail)? What privacy / sensitivity class does the data carry?
4. **Evidence-package shape.** What does the CV Engineer have to produce or contribute to for a production release in this vertical? Name the artefacts (safety case, pre-submission document, model card + residual-risk packet, demographic subgroup evaluation, FRVT-style report). Point at the methodology / template reference where one exists.
5. **Handoff contracts.** Who are the three most important downstream consumer teams? For each, state the contract shape (chapter 04) in one bullet: autonomy / planner / controller / clinician / UI / regulator.
6. **Peer owners who live next door.** The CV Engineer owns the ML-engineering slice. Who owns the rest? Name real-world role titles (functional-safety practitioner, regulatory-affairs lead, information-security officer, clinical lead, mission-systems PM) and / or the AICG-ladder peer tracks ([`CURRICULUM.md`](../../../CURRICULUM.md)).
7. **What breaks in the perception stack if this vertical shape is ignored?** Name two concrete failure modes and the production consequence of each. E.g., for medical: "A retraining event that is not covered by the active PCCP triggers a re-submission requirement, delaying the release by months"; for AV: "A new class in the ontology that autonomy did not co-sign causes the planner to misclassify at runtime, surfacing in a corner-case incident."
8. **Where in this curriculum is the depth owned?** Link to `mod-110` or `mod-111` as appropriate, and to the specific adjacent modules (`mod-108` for evaluation, `mod-109` for compression, `mod-107` for data engineering) that carry the depth.

## Requirements

- One page, ≤ 1,000 words.
- Every rulebook citation links to an authoritative source. No Wikipedia links in the rulebook section.
- Every claim about an artefact ("the safety case contains X") must be traceable to the source rulebook or an industry-canonical reference. If you cannot trace it, write `<!-- needs-research: ... -->` instead of guessing.
- Peer-owner section names real roles / real tracks, not vague "the safety team".
- Failure-mode section is specific to the chosen vertical — not generic "model drift" claims.

## Starter guidance

- Begin by reading chapter 06's row for your vertical. Then pull the rulebook references from [`../resources.md`](../resources.md) and skim the first page or two of each. The job is to capture the *shape*, not to become a regulatory-affairs expert.
- The first draft is always too broad. Cut aggressively — if the shape map applies equally to three verticals, it is not yet specific to the one you chose.
- Where a standard is extensive (ISO 26262 is 10+ parts, 1,000+ pages; the EU AI Act is 100+ articles), pick the handful of clauses that actually bend the ML-engineering practice and name those. You do not need to cite every clause.
- The failure-mode section is best written by imagining a scenario and working backwards: "Imagine the perception team ships without doing X. What breaks? Where? How bad?"

## Acceptance criteria

The exercise is complete when:

- A CV Engineer peer who has never worked in your chosen vertical can read the one page and leave with the right shape — which rulebook, which deployment surface, which evidence package, which peers, which failure modes.
- Every rulebook citation links to an authoritative source.
- Every artefact claim is traceable or flagged `<!-- needs-research: ... -->`.
- The failure-mode section names two concrete, vertical-specific failures with production consequences.
- The depth-pointer section links to the right `mod-110` / `mod-111` / adjacent modules.

## Stretch goals

- Repeat the exercise for a second vertical. The second map will be faster than the first; the diff between the two is itself an interesting artefact — "which parts of the perception-stack work are vertical-invariant and which parts are truly bent by the rulebook?"
- Draft a one-paragraph briefing for an *executive* consumer (board, CMO, SVP of Clinical Affairs, programme sponsor) in your chosen vertical. Different audience, different frame; the engineering content is the same.
- For the regulated verticals (AV, medical, defense), sketch the "evidence-authoring cadence" — what the CV Engineer produces per release vs per month vs per year, and what signoffs each artefact needs. This is where the chapter-06 shape meets chapter-01's role-scope memo.
