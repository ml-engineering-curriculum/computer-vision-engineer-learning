# exercise-05: CV-Engineer Promotion Rubric Authoring

**Estimated effort:** 3 hours.

## Objective

Author **the CV-engineer promotion rubric for one hypothetical CV organisation** — L20 → L40 across five dimensions, with per-level descriptors specific enough that a calibration meeting can use them without further editing. Alongside the rubric: the **design-review one-pager template + reviewing-lens checklist** the staff engineer runs weekly, and the **mentorship-cadence template** (growth-plan artefact + calibration-meeting agenda + boundary-to-manager cheat-sheet). This exercises chapter 06 and the chapter-01 boundary.

## Prerequisites

- Chapters 01 + 06 of this module.
- Preferably: exercise-01 (the roadmap), exercise-02 (the paper-reading cadence that chairs rotate through), exercise-03 (briefings the L30 engineer learns to co-author), exercise-04 (the register that the L30 learns to populate).
- Familiarity with the chapter-01 boundary table (staff CV engineer vs. `ai-infra-team-lead`).

## Problem statement

### Part 1 — pin the organisation and the IC ladder

Pin at the top of `01_rubric/README.md`:

- The organisation (from exercise-01 or a fresh pin).
- The CV-engineer ladder levels in scope — this exercise targets **L20 → L40** on the IC side. Name whether the organisation also has an L15 associate / new-grad level (optional; author the L20 descriptor with new-grads in mind if so).
- The relationship to peer-track ladders (generalist [`ml-engineer`](../../../ml-engineer-learning/) at L20, generalist [`senior-ml-engineer`](../../../senior-ml-engineer-learning/) at L30, generalist [`staff-ml-engineer`](../../../staff-ml-engineer-learning/) at L40) — whether CV-engineer titles are a parallel ladder or a specialisation lane.
- The sign-off process — who authors (this role), who owns (engineering manager), who calibrates (cross-track calibration panel), who approves (VP + HR).

### Part 2 — the five dimensions

Author `02_dimensions.md` — the per-dimension rubric framing:

1. **CV technical craft.**
2. **Engineering practice.**
3. **Scope + impact.**
4. **Collaboration + communication.**
5. **Program leadership + mentorship.**

For each dimension:
- 1-paragraph definition of what the dimension means in this organisation.
- Why the dimension matters (what it captures that others don't).
- Named cross-track anchors — e.g., "Engineering practice should match the organisation's engineering-practice rubric authored by `ai-infra-team-lead`; CV-craft is CV-specific and is this role's to author."

### Part 3 — the per-level descriptors

Author `03_levels/L20.md`, `L25.md`, `L30.md`, `L40.md`. Each level file has:

- A one-paragraph **summary descriptor** — "an engineer at this level operates this way."
- A **per-dimension descriptor** for each of the 5 dimensions — concrete enough that a calibration conversation can say "yes, this engineer is at this level on this dimension" rather than "it depends."
- **Behavioural indicators** — 2–3 observable things an engineer at this level does (e.g., for L30 CV craft: "has shipped a Model Card that passed staff-engineer review on the first pass; can defend hyperparameter choices against a peer L30; has authored at least one Datasheet per [mod-107 chapter 06](../../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md)").
- **Anti-patterns / signals-of-not-yet-at-this-level** — 2–3 signs that the engineer is not yet at this level on this dimension (e.g., for L30 CV craft: "re-runs the same training recipe + swaps datasets, without pre-specifying an eval plan").
- The **growth into the next level** — what work moves them forward.

The descriptors must be grounded in the curriculum modules — for L30 CV craft, cite which of mod-101 through mod-111 the engineer must be fluent in; for L40, cite the full stack + this module.

### Part 4 — the ladder-neighbour + principal-boundary callouts

Author `04_ladder_neighbours_and_principal.md`:

- **Ladder neighbours at L40**: what sits sideways at the same level ([`staff-ml-engineer`](../../../staff-ml-engineer-learning/), [`ai-infra-team-lead`](../../../ai-infra-team-lead-learning/), [`senior-agentic-ai-engineer`](../../../senior-agentic-ai-engineer-learning/), [`ai-infra-senior-architect`](../../../ai-infra-senior-architect-learning/)); how the rubric refers to their rubrics without replacing them; how dual-track promotion (a CV-staff engineer co-promoting with agentic-staff, for example) is handled.
- **Ladder above at L50**: what belongs to [`principal-ml-engineer`](../../../principal-ml-engineer-learning/) (industry-wide direction, board-level framing, multi-year platform bets) — explicitly cited as **out of scope** of this rubric; the principal rubric is a separate document.
- **Ladder below at L15 / L10**: what belongs to [`ai-infra-junior-engineer`](../../../ai-infra-junior-engineer-learning/) and new-grad / associate levels — explicitly cited.
- **Cross-cutting at L25–L35**: what the peer tracks ([`model-evaluation-engineer`](../../../model-evaluation-engineer-learning/), [`ai-risk-engineer`](../../../ai-risk-engineer-learning/), [`ai-infra-mlops`](../../../ai-infra-mlops-learning/), [`ai-infra-performance`](../../../ai-infra-performance-learning/), [`fine-tuning-engineer`](../../../fine-tuning-engineer-learning/), [`ai-infra-security`](../../../ai-infra-security-learning/)) own that a CV engineer should recognise but not absorb.

### Part 5 — the design-review one-pager template + reviewing lens

Author `05_design_review/`:

- `one_pager_template.md` — the chapter-06 one-pager shape (problem / context / proposal / alternatives considered / open questions / risks + mitigations / timeline + exit criteria), with inline guidance on what each section looks like at L25-authored vs L30-authored quality.
- `reviewing_lens_checklist.md` — the staff engineer's read: the chapter-06 six reading-lens items (problem clarity / alternatives realness / eval plan / deployment target realism / risk-register implications / boundary cleanliness), each with 2–3 specific questions to ask and 2–3 signs of a weak answer.
- `meeting_shape.md` — the 45-minute meeting agenda (pre-read; owner walks open questions; discussion; decisions — approved / approved with revisions / send back). The three legal decision outcomes + the decisions-recorded-in-the-one-pager discipline.
- `example_review.md` — one worked example: a hypothetical L30-owned design-review one-pager on a real (but hypothetical-to-this-org) CV project, with the staff engineer's review comments inline. Show the voice of a staff review — pointed, specific, on-the-reviewing-lens.

### Part 6 — the mentorship-cadence template

Author `06_mentorship_cadence/`:

- `growth_plan_template.md` — the chapter-06 growth-plan artefact: which rubric dimension is the gap vs. the next level; concrete projects / probes / mentorship assignments; timeline + measurement; signatures (engineer + staff engineer + engineering manager).
- `calibration_meeting_agenda.md` — the quarterly / bi-annual calibration meeting: who attends, what the pre-read is (promotion packets + technical-bar inputs), the walking-the-rubric discipline, the three legal decisions (promote / not promote / deferred with named gap).
- `boundary_to_manager_cheat_sheet.md` — the chapter-06 scenarios + the IC-lane-vs-manager-lane response for each. Include at least the 3 scenarios from chapter 06 (missing promotion target; burnout signal; hiring loop) + author 2 more (scope creep onto the staff-engineer's plate; the "shadow manager" drift; a peer who challenges the technical bar with unexamined authority).
- `example_growth_plan.md` — one worked growth plan: a hypothetical L30 engineer with a specific gap; the plan to close it; what measurement at 6 months looks like.

### Part 7 — the technical-bar input into promotion packets

Author `07_technical_bar_input_template.md` — the required artefact the staff engineer supplies into every CV-track promotion packet:

- Candidate name + current level + proposed level.
- Per-dimension assessment against the rubric (one short paragraph per dimension).
- Specific work-product evidence for each dimension (links to Model Cards, Datasheets, design-review one-pagers, register rows, briefing-pack contributions, paper-triage notes, chair-rotation notes).
- Clear "operates at proposed level" / "operates at current level" / "mixed" call per dimension.
- The overall technical-bar-input call.
- Named deferrals (what this input does NOT cover — delivery reliability, interpersonal, scope-management, burnout, team-fit — those are the engineering manager's).

This is **the input the engineering manager reads** when authoring the promotion packet. It is not the packet; it is one artefact inside the packet.

### Part 8 — one worked calibration

Author `08_worked_calibration/`:

- `candidate_01_packet_excerpt.md` — a hypothetical L25 → L30 promotion candidate packet excerpt (including the technical-bar input per Part 7).
- `candidate_02_packet_excerpt.md` — a hypothetical L30 → L40 promotion candidate (harder — this crosses the IC lane / program-leadership threshold).
- `calibration_discussion.md` — the record of the calibration discussion against the rubric for each candidate; the decision; the growth-plan follow-up if not promoted.

## Requirements

1. **A pinned organisation + ladder context** (Part 1).
2. **Five dimensions defined** (Part 2) with cross-track anchors to peer rubrics.
3. **Per-level descriptors for L20 / L25 / L30 / L40** (Part 3) each with summary + per-dimension descriptor + behavioural indicators + anti-patterns + growth-into-next-level, grounded in the curriculum modules.
4. **Ladder-neighbour + principal-boundary callouts** (Part 4) explicitly deferring out-of-scope work to the correct rubric.
5. **The design-review toolkit** (Part 5) — one-pager template + reviewing-lens checklist + meeting shape + one worked example.
6. **The mentorship-cadence toolkit** (Part 6) — growth plan + calibration agenda + boundary-to-manager cheat sheet with 5+ scenarios + one worked growth plan.
7. **The technical-bar input template** (Part 7) explicitly defering non-ML-lane work to the engineering manager.
8. **One worked calibration** (Part 8) showing both an L25 → L30 and an L30 → L40 case against the rubric.

## Starter guidance

- **The per-level descriptors are the hardest part.** They are what the calibration meeting actually uses. Vague descriptors ("the engineer is senior-level") are unusable; concrete descriptors ("the engineer authors a design-review one-pager that passes staff review on the first pass; has run at least one chapter-03 probe; has co-authored at least one chapter-04 briefing") can be checked against work products.
- **Ground the descriptors in curriculum modules.** An L30 CV engineer is fluent in [mod-101](../../mod-101-cv-role-and-perception-stack-architecture/) through [mod-111](../../mod-111-cv-verticals-medical-geospatial-industrial/) at a defined depth; an L40 is fluent at full depth + this module. The rubric cites the modules by name. Future-staff-engineer reading the rubric can map their calibration back to the curriculum.
- **Honour the boundary.** The rubric is the IC-lane rubric only. It does NOT grade on delivery-reliability, interpersonal, headcount management, performance management — those are the engineering manager's. If your rubric has an "owns team culture" row, stop and reroute it to `ai-infra-team-lead`'s rubric.
- **The behavioural indicators are falsifiable.** "Engineer demonstrates leadership" is unfalsifiable. "Engineer has chaired the paper-reading group twice in the last year, delivered a post-meeting changelog line each time, and shepherded one probe to a roadmap-input ticket" is falsifiable. Rewrite until every indicator is falsifiable.
- **Ladder-neighbour callouts prevent scope creep.** Without them, the CV-staff rubric drifts to cover everything a staff IC might do, becoming both too strict and too loose at once. Explicit deferrals to [`staff-ml-engineer`](../../../staff-ml-engineer-learning/), [`ai-infra-team-lead`](../../../ai-infra-team-lead-learning/), and [`principal-ml-engineer`](../../../principal-ml-engineer-learning/) keep the rubric clean.
- **The design-review toolkit must survive you.** The staff engineer rotates out of the seat eventually; the next staff engineer reads the toolkit and runs the review cadence. The test is: a competent L30 can promote into the seat, pick up `05_design_review/`, and run next week's review without you.
- **Worked examples ground abstract patterns.** A rubric without a worked calibration is theory; a rubric with two worked calibrations is used. Make the calibration discussions specific — real dimensions, real evidence, real decisions.

## Acceptance criteria

A reviewer can:

1. Open the rubric's level files and name, in one sentence per dimension per level, what differentiates L20 from L25 from L30 from L40.
2. Find at least one curriculum-module citation for each per-level CV-craft descriptor.
3. Open the ladder-neighbour section and find at least 3 explicit deferrals (to [`staff-ml-engineer`](../../../staff-ml-engineer-learning/), [`ai-infra-team-lead`](../../../ai-infra-team-lead-learning/), [`principal-ml-engineer`](../../../principal-ml-engineer-learning/) and the peer tracks).
4. Open the design-review toolkit and run a weekly review for the week after reading it, with no further coaching.
5. Open the mentorship-cadence boundary cheat-sheet and find the IC-lane / manager-lane split for at least 5 scenarios.
6. Read the worked calibration and understand what the decision was and why.

Self-check: hand `03_levels/L30.md` + `03_levels/L40.md` to a colleague (ideally one working in a non-CV staff seat) and ask *"what are the three biggest differences between an L30 and an L40 CV engineer at this organisation?"* If their answer does not mention program leadership, scope + impact across multiple teams, and the specific shift from "owns a product's CV surface" to "owns the CV portfolio's roadmap + register + rubric", the descriptors need tightening.

## Stretch goals

- **Add an L50 boundary row**: author a one-page descriptor of what [`principal-ml-engineer`](../../../principal-ml-engineer-learning/) at L50 does on top of L40, explicitly as the boundary descriptor (not the full principal rubric, which belongs to that track).
- **Dual-track promotion**: author a worked case of a candidate co-promoting on the CV-staff and [`senior-agentic-ai-engineer`](../../../senior-agentic-ai-engineer-learning/) tracks — what each rubric contributes, how the two calibrate against each other.
- **Compensation-band tie-in** (if relevant): note which rubric levels tie to which compensation bands, explicitly sign-posting that the band mapping is the engineering-manager + HR's call, not the rubric's.
- **Calibration-failure post-mortem**: author a hypothetical case of a promotion that went wrong (engineer promoted on insufficient evidence, or denied on insufficient calibration) + the post-mortem naming what the rubric should have caught and did not. Use it to refine the rubric.
- **Cross-track calibration**: run a hypothetical cross-track calibration meeting with the generalist [`staff-ml-engineer`](../../../staff-ml-engineer-learning/) rubric and the CV-staff rubric side-by-side on a candidate who could sit on either ladder. Document the comparison; identify misalignments.
- **Rubric-versioning**: author v2 of the rubric after a hypothetical 12-month elapse (new curriculum modules added; new peer tracks added; new vertical regulatory regime). Record what changed and why.
