# exercise-01: Role Scope and Deferral Contract

**Estimated effort:** 2 hours.

## Objective

Author the role-scope + deferral memo (chapter 01's worked example) for a specific, concrete organisational scenario. The memo is the artefact a staff-altitude CV Engineer uses to align hiring managers, peer leads, and downstream consumers on **what the role owns, what it defers, and what it declares out of scope**. This exercise exists so that by the end of this module you can write that memo quickly and correctly — because you will be asked to in every new role, every re-org, and every executive read-out.

## Prerequisites

- Chapter 01 of this module ([`../01-cv-engineer-role-on-the-level-ladder.md`](../01-cv-engineer-role-on-the-level-ladder.md)).
- [`CURRICULUM.md`](../../../CURRICULUM.md) — level ladder, peer roles, defer-up/defer-down map.
- [`PREREQUISITES.md`](../../../PREREQUISITES.md) — what is assumed, what is linked out.

## Problem statement

You have been hired as the first Computer Vision Engineer (level 40, IC) at a scenario of your choice from the list below. Write a 1–2 page role-scope memo that you will circulate to the hiring manager, the peer leads, and the three most important downstream consumer teams in your first week.

Pick one scenario (invent names and specifics freely so long as the engineering shape is coherent):

- **A.** A Series B autonomous-trucking startup building a highway-only Level-4 stack. 28 engineers total; existing team includes a senior-ml-engineer (L30) running training, a platform engineer owning the car-side compute, and an autonomy lead who currently also owns perception by default.
- **B.** A FAANG-scale AR/XR org inside a bigger consumer-electronics company. Existing CV team is 12 engineers; you are the first L40 hire into a sub-team that owns on-device scene understanding for a next-generation headset.
- **C.** A medical-imaging company at Series C, running an FDA-cleared SaMD product for radiology triage. Existing CV team is four L30 engineers; you are the first L40 hire; clinical / regulatory / platform teams exist and are jealous of perception's scope.
- **D.** A publicly-listed defense contractor hiring into a geospatial-intelligence programme. Mixed cloud + air-gapped edge; existing team is six engineers split between L25 and L30; the programme sponsor is a general officer who reads one-page memos.

## Requirements

Your memo must contain, at minimum:

1. **Role title + level + family.** One sentence pinning the role onto the ladder.
2. **Owns.** 5–8 bullet points of what this role owns at this scenario. At least three must be concrete artefacts (not just topics) — e.g., "the perception message schema v1.0", "the quarterly per-slice robustness evaluation report", "the compressed-edge-model release contract for the Jetson Orin surface". Draw from chapters 02–04 of this module.
3. **Defers down.** Which lower-level or lower-altitude peer roles absorb which responsibilities. Name roles from [`CURRICULUM.md`](../../../CURRICULUM.md).
4. **Defers sideways.** Which peer-level (L30) and co-altitude (L40) roles share scope with named co-signed artefacts.
5. **Defers up.** Which L50+ decisions are explicitly out of your scope and sit with `principal-ml-engineer` (or equivalent).
6. **Out of scope.** 2–4 explicit "not my job" statements, each with a reason and a named alternative owner. (Example: "functional-safety-practitioner leadership — sits with the FS Engineer per ISO 26262; I author the ML-engineering evidence slice only.")
7. **First-quarter artefacts.** A 90-day list of concrete artefacts you will produce (perception stack diagram, handoff contracts, model-card template, eval plan, monitoring dashboard, paper-reading cadence). Three to six items.
8. **Known risks.** 2–3 risks of the scope *not* landing as written, with the specific failure mode. (E.g., "Autonomy continues to treat perception as a subfolder of their repo, we lose the handoff contract, and schema changes break the planner silently.")

The memo should be readable by a non-CV peer in under ten minutes. Length 1–2 pages, Markdown or your doc tool of choice.

## Starter guidance

- Read chapter 01 all the way through before you start writing; the "example role-scope memo" there is deliberately similar in shape to what you will produce. Deviate from it where your scenario demands, but stay on the same bones.
- Cross-check your "owns" list against chapters 02 (stack blocks) and 04 (contracts). Every item should map to a stack block or a contract.
- Cross-check your "defers" list against [`CURRICULUM.md`](../../../CURRICULUM.md) and [`PREREQUISITES.md`](../../../PREREQUISITES.md). Every deferral must name a real level/role from the ladder, not a vague "the platform team."
- Resist the urge to pad. The right memo is specific. "Owns the perception stack" is wrong; "Owns the on-car perception message schema, the training-job + eval-job contracts, the quarterly per-slice evaluation + model card packet, and the compressed-edge-model release contract for the Jetson Orin surface" is right.
- Scenario-D folks should be explicit about which parts of the work are conducted in a classified compartment they cannot discuss outside it — the memo structure itself is unclassified, but the audience split matters.

## Acceptance criteria

The memo is complete when a reviewer can:

- Identify the chosen scenario and the shape of the role in under 60 seconds.
- Name at least five concrete artefacts the role owns.
- Name at least three roles the scope defers to, each with a real level and a real responsibility handed over.
- Identify two or more explicit "out of scope" statements with reasons.
- Trace every ownership claim back to either chapter 02 (stack blocks) or chapter 04 (contracts) of this module.
- See a 90-day artefact list that is deliverable by one engineer in one quarter and that advances the perception-stack maturity measurably.

A useful self-check: re-read your memo pretending you are the autonomy / clinical / platform / programme lead you will deliver it to. Does it close the scope ambiguities they are most likely to raise, or does it open new ones?

## Stretch goals

- Draft the three most important **follow-up contract memos** (one per downstream consumer team you will deliver to in the scenario). The contract memo template is in chapter 04's "Example: a handoff memo for a new perception consumer" sidebar.
- Add a **"what I expect to deliver in year 2 that I cannot deliver in year 1"** short paragraph — the roadmap one altitude above the first-quarter artefact list. This is where the paper-reading cadence (chapter 07) feeds back in.
- For scenario D specifically, draft the unclassified executive one-pager that the programme sponsor would read, redacted below the first-paragraph summary.
