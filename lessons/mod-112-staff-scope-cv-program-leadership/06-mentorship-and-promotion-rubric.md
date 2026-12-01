# Mentorship of L25–L30 CV Engineers and the CV-Engineer Promotion Rubric

## Why this matters

At level 40 the staff CV engineer's single highest-leverage activity is **raising the level of the CV engineers below them**. The reason is arithmetic:

- One staff engineer shipping their own code can author on the order of 1 PR per week at depth.
- One staff engineer who **raises the technical bar** of 5 L30 engineers by one level each can produce the equivalent of 5 staff engineers' worth of output — compounding across the next hiring cohort, the next promotion cycle, and the organisation's next five years.

The CV field makes this even more acute because:

- The space is **fast-moving** (per chapter 03) and the intuition for which technique fits which problem is hard to transfer except through design review and mentorship.
- The regulated-vertical slice (per [mod-110](../mod-110-perception-for-autonomous-systems/) + [mod-111](../mod-111-cv-verticals-medical-geospatial-industrial/)) has specific evidence-package craft that the industry does not train for formally; the next generation of staff CV engineers develops the craft by **doing it alongside someone who has done it**.
- The **portfolio-scope** instincts (chapter 02 build-vs-adopt, chapter 05 risk-register thinking) do not transfer from code review alone; they transfer when the senior engineer is explicitly taught to see through the staff-engineer's lens.

This chapter covers:

1. **The technical-bar stance** — how the staff CV engineer sets the bar without slipping into the manager's lane.
2. **Design-review discipline** — the cadence and shape of CV design reviews the staff engineer runs.
3. **The CV-engineer promotion rubric** — the per-level column criteria the staff engineer authors for the organisation.
4. **Calibration + growth-conversation cadence** — how the mentorship is operationalised within the IC / manager split.
5. **The handoff to [`ai-infra-team-lead`](../../../ai-infra-team-lead-learning/)** (peer, level 40) — what the manager owns that the staff engineer does not.

The exercise (exercise-05) is the CV-engineer promotion rubric for one hypothetical organisation.

## The technical-bar stance — IC-lane mentorship, not shadow management

The staff CV engineer's mentorship lives inside **the technical-bar lane** — the boundary from chapter 01 is explicit:

| Activity | Staff CV engineer (IC lane) | `ai-infra-team-lead` (manager lane) |
|---|---|---|
| Code review on architecture + correctness + CV-craft | Owns | Reviews delivery / cross-team coordination implications |
| Design review | Owns | Attends for capacity / timeline awareness |
| Technical-depth growth conversation | Owns — monthly / quarterly | Attends occasionally; receives summary |
| Career-growth 1:1 (interpersonal, burnout, scope, compensation) | Not in scope | Owns — weekly / biweekly |
| Performance review authoring | Supplies technical-bar input | Owns |
| Hiring-loop technical screen | Owns the technical interview | Owns the loop |
| Headcount / team-split decisions | Not in scope | Owns |
| Disciplinary / PIP conversations | Not in scope | Owns |

The failure pattern is the staff engineer who drifts into the manager lane because "the team needs it" — doing 1:1s about career growth, running PIPs, authoring performance reviews single-handedly. This is **manager-shaped work in disguise**; if the organisation genuinely needs that done, the organisation needs a manager, not an IC doing manager-shaped work in disguise. The staff engineer's job is to flag the gap, not to fill it.

**What does belong in the staff engineer's mentorship:**

- 1:1s focused specifically on **technical growth** — walking a design, reviewing a paper, rehearsing a presentation, stress-testing an architecture.
- **Design review** attendance + co-authoring.
- **Pair-work** on hard CV-craft problems — debugging a distribution shift, authoring a Model Card, running a probe from chapter 03.
- **Chairing rotation** for the paper-reading group (chapter 03) — delegating the chair seat is a direct growth opportunity for an L30 progressing toward L40.
- **Writing feedback** — the staff engineer edits the L30's PR descriptions, design docs, Model Cards, briefing memos.

## Design-review discipline

Design reviews are the single highest-signal mentorship surface. A production CV design-review cadence:

### The design-review one-pager

Before any non-trivial CV project (new model, new pipeline, new deployment, non-trivial retraining) ships, the owning L25–L30 engineer authors a **design-review one-pager**:

```
# Design review — <project>
Owner: <L25–L30 name>
Reviewers: <staff engineer, peer L30, infra lead if applicable>
Review slot: <date>

## Problem
1–2 paragraphs — what we are trying to do, for whom, why.

## Context
Current state; who uses what today; links to the roadmap row this touches
(chapter 02); the register row(s) it will create or affect (chapter 05).

## Proposal
The modelling approach + the data approach + the eval plan + the deployment
target. Concrete enough to argue about.

## Alternatives considered
2–3 real alternatives with pros / cons, not strawmen.

## Open questions
What we specifically want the review to help answer.

## Risks + mitigations
3–5 real risks. Not boilerplate.

## Timeline + exit criteria
Rough weeks per milestone + the pass bar the model must meet to ship.
```

The one-pager is **the artefact**, not the slide deck. The review reads the one-pager; the meeting discusses the alternatives + open questions.

### The staff engineer's reviewing lens

Reading the one-pager, the staff engineer reads for:

1. **Problem clarity** — is the problem actually stated, or is it the technique dressed up as a problem? A common L30 failure mode: "We will implement [new paper] on [new dataset]." That is a technique and a dataset, not a problem. Push back: *what user outcome does this unlock?*
2. **Alternatives realness** — are the alternatives real, or are they 2 strawmen set up to lose? Push back when they are strawmen.
3. **Eval plan** — does the design pre-specify how it will be measured, with the slices + CIs + fairness slices from [mod-108 chapter 04](../mod-108-cv-evaluation-robustness-and-safety/) + [mod-108 chapter 07](../mod-108-cv-evaluation-robustness-and-safety/)? If not, this is the single highest-value piece of mentorship: *author the eval plan before you train the model*. Pre-specifying the eval is the single skill-shift between an L25 engineer and an L30 one.
4. **Deployment target realism** — is the compute / latency / memory budget known? Is the deployment target (cloud, edge, which SKU) pinned? [mod-109](../mod-109-cv-model-compression-and-edge-deployment/) depth.
5. **Risk register implications** — if this ships, what register row (chapter 05) does it create or change? Does the project owner know?
6. **Boundary cleanliness** — is the project asking the CV engineer to do governance work, infra-architecture work, regulatory work that belongs to a peer? Call it out.

The reviewing lens is not "did you pick the right paper to implement." It is **"are you solving the right problem, with the right evidence plan, with clean peer-handoffs, with the right next-level thinking on operational + risk implications."**

### The review meeting shape

- 45 minutes.
- Pre-read required; the owner does not re-present the one-pager.
- First 10 minutes: owner walks the open-questions section.
- Next 25 minutes: discussion, chaired by the owner (not the staff engineer — the staff engineer is a reviewer, not the chair).
- Final 10 minutes: decisions. Three legal outcomes: **approved**, **approved with specified revisions** (named revisions, re-review date), **send back for rewrite**.

The decisions are **written into the one-pager** by the owner within 24 hours. The one-pager then lives in version control as the design-decision record.

### The cadence

- Weekly 1-hour slot held on the staff engineer's calendar for CV design review.
- Owners book into the slot when they have a one-pager ready.
- Weeks with no one-pager: the slot is paper-reading-group prep or the register scan.

## The CV-engineer promotion rubric — the levels

The promotion rubric is the artefact the organisation uses to **level, promote, and calibrate CV engineers** consistently across teams. The staff CV engineer authors it; the engineering manager owns the actual promotion process; both sign.

The rubric spans L20 → L40. Each level has columns for the dimensions of the role and a per-level descriptor of what "operates at this level" looks like.

### The dimensions

Five load-bearing dimensions for a CV engineer:

1. **CV technical craft** — modelling + training + eval + deployment skill in the CV domain.
2. **Engineering practice** — code, tests, PR discipline, documentation, debugging, reproducibility.
3. **Scope + impact** — the size of the surface the engineer owns; how many teams / products / users their work reaches.
4. **Collaboration + communication** — writing, design review, cross-team work, cross-audience communication (chapter 04).
5. **Program leadership + mentorship** — paper-currency, platform decisions, mentoring others, promotion-rubric authoring. Starts appearing at L30 and dominates at L40.

### The per-level descriptors

A worked rubric (the exercise instantiates this for one organisation):

#### L20 — Computer Vision Engineer

- **CV craft**. Can implement standard CV pipelines (train / eval / deploy a detection or segmentation model from [mod-103](../mod-103-detection-segmentation-tracking-production/)-level primitives). Can defend hyperparameter choices against a senior reviewer. Is aware of (but may not yet master) the vertical-specific modules ([mod-110](../mod-110-perception-for-autonomous-systems/) / [mod-111](../mod-111-cv-verticals-medical-geospatial-industrial/)).
- **Engineering practice**. Ships clean, tested PRs. Follows the team's tracking + registry discipline (chapter 02). Writes a readable PR description + documentation.
- **Scope + impact**. Owns well-scoped tasks within one team, with regular mentorship from an L25–L30.
- **Collaboration**. Attends design reviews; can co-author a design-review one-pager with a senior; participates in paper-reading group as a reader.
- **Program leadership**. N/A at this level — not in scope.

#### L25 — Mid Computer Vision Engineer

- **CV craft**. Can **choose** the right CV approach for a well-scoped problem — not just implement a specified approach. Fluent in the eval + robustness discipline ([mod-108](../mod-108-cv-evaluation-robustness-and-safety/)) and authors Model Cards that pass staff review on the first pass. Working knowledge of model compression + edge-deploy ([mod-109](../mod-109-cv-model-compression-and-edge-deployment/)) for at least one target.
- **Engineering practice**. Reviews L20 PRs with substantive feedback. Owns the reproducibility of their pipelines end-to-end. Writes design-review one-pagers.
- **Scope + impact**. Owns a feature / component end-to-end — shipping to production with clear SLAs. One person can be absent from their workstream for a week without it stalling.
- **Collaboration**. Presents at paper-reading group; chairs the group on rotation. Writes cross-team documents (PR descriptions, Datasheets, Model Cards) that compose with the chapter-04 briefing patterns.
- **Program leadership**. N/A to light — can take on a probe (chapter 03) from the staff engineer.

#### L30 — Senior Computer Vision Engineer

- **CV craft**. Fluent in the full track including 3D ([mod-104](../mod-104-3d-vision-nerf-and-gaussian-splatting/)), VLMs ([mod-105](../mod-105-vision-language-and-multimodal-models/)), generative ([mod-106](../mod-106-generative-vision-and-diffusion/)), the data program ([mod-107](../mod-107-cv-data-engineering-and-synthetic-data/)), at least one vertical ([mod-110](../mod-110-perception-for-autonomous-systems/) or [mod-111](../mod-111-cv-verticals-medical-geospatial-industrial/)). Can author the ML-engineering slice of a regulated-vertical evidence package per [mod-111 chapter 03](../mod-111-cv-verticals-medical-geospatial-industrial/03-fda-samd-gmlp-pccp-ml-engineering-slice.md) with staff review.
- **Engineering practice**. The technical-bar role-model for their team — mentors L25s on PR + testing + reproducibility practice. Owns the on-call for their team's CV systems.
- **Scope + impact**. Owns a full product's CV surface. Their absence for two weeks is noticed but not fatal — they have apprenticed the L25s to cover.
- **Collaboration**. Authors cross-audience briefings (chapter 04) with staff-level editing. Represents the CV team in cross-track meetings with [`ai-infra-mlops`](../../../ai-infra-mlops-learning/), [`ai-risk-engineer`](../../../ai-risk-engineer-learning/), [`model-evaluation-engineer`](../../../model-evaluation-engineer-learning/), etc. Co-leads design reviews.
- **Program leadership**. Chairs the paper-reading group on rotation. Runs probes from the chapter-03 cadence. Mentors L20s + L25s with the staff engineer's coaching. Co-authors the chapter-02 roadmap rows for their area.

#### L40 — Staff Computer Vision Engineer (this role)

- **CV craft**. Fluent across all 11 technical modules at the depth each demands. Can defend any technical choice in the stack to a principal-level reviewer.
- **Engineering practice**. Can still ship when required; sets the technical bar; reviews the hardest PRs. Does not dominate the code-authorship because the leverage is elsewhere.
- **Scope + impact**. **Multi-team CV portfolio** — the five artefacts of this module (roadmap, cadence, briefing pack, risk register, promotion rubric).
- **Collaboration**. Writes to all five audiences (chapter 04). Owns the handoff contracts with peer tracks (chapter 05). Is the technical voice of CV engineering in the organisation.
- **Program leadership**. **The role**. Authors the roadmap. Runs the cadence. Owns the register. Mentors L25–L30. Authors the rubric. Cites the boundary up to principal ([`principal-ml-engineer`](../../../principal-ml-engineer-learning/), level 50) on industry-wide direction.

### The ladder-neighbours — related tracks at the same level

The rubric also names **what this role is not** in terms of level-40 peers:

- [`staff-ml-engineer`](../../../staff-ml-engineer-learning/) (level 40, generalist). A CV engineer promoted to L40 is not interchangeable with a staff-ML engineer promoted to L40; the organisations with both are the ones that have decided CV is substantial enough to merit a dedicated seat.
- [`ai-infra-team-lead`](../../../ai-infra-team-lead-learning/) (level 40, engineering-manager path). Promotion across the ladder (IC → manager) is a separate decision with its own criteria; the staff CV rubric is the IC-ladder rubric only.
- [`senior-agentic-ai-engineer`](../../../senior-agentic-ai-engineer-learning/) (level 40). CV-staff-engineers who deepen into agentic-perception (VLMs as tools for agents, per [mod-105](../mod-105-vision-language-and-multimodal-models/)) can co-promote; the rubric names the co-promotion possibility but is not the agentic-staff rubric.
- [`ai-infra-senior-architect`](../../../ai-infra-senior-architect-learning/) (level 40). The architecture-track counterpart.

### The ladder-above — the principal boundary

The rubric is explicit about what sits **above** L40 and belongs to [`principal-ml-engineer`](../../../principal-ml-engineer-learning/) (level 50):

- Industry-wide ML direction (what the field will look like in 3–5 years).
- Board-level AI-strategy framing.
- Cross-organisation technical representation (industry committees, academic partnerships, standards-body participation).
- Multi-year platform bets (betting on a specific accelerator family, foundation-model licensing posture, build-vs-buy at company-strategy level).

A staff CV engineer who feels the pull up should be explicit with their manager about it; the growth from L40 to L50 is a separate rubric (not in this module's scope — the `principal-ml-engineer` track owns it).

## Calibration — how the rubric is operationalised

Per-level descriptors by themselves are not enough; the rubric lives or dies on **calibration** across the organisation:

### Calibration meetings

Quarterly or bi-annual meeting with:
- The staff CV engineer (this role).
- The engineering manager(s) of CV teams.
- Representative staff / principal from peer tracks (to check CV is not lenient / strict vs. generic staff-ML).

The meeting walks:
- Each engineer under consideration for promotion in the cycle.
- The engineer's packet (the engineering manager's deliverable).
- The technical-bar input (the staff engineer's deliverable).
- Discussion against the rubric's per-level descriptors.
- Decision: promote / not promote / deferred with named gap.

The staff CV engineer **owns the technical-bar input** and is **a participant in the decision**, not the decider — the engineering manager + their management chain own the decision.

### The growth-plan artefact

For each L25 / L30 engineer the staff engineer mentors, a **growth-plan artefact** (co-authored with the engineer, shared with the engineering manager):

- Which dimension(s) of the rubric are the gap vs. the next level.
- Concrete projects / probes / mentorship assignments that would close the gap.
- Timeline + measurement — how we will know in 6 months whether the gap closed.
- Signed by engineer + staff engineer + engineering manager.

This is **a technical-growth plan**, not a performance improvement plan — the latter is the engineering manager's instrument. If the gap is behavioural / interpersonal / delivery-reliability, the staff engineer hands it over to the manager and does not try to fix it.

## The handoff to `ai-infra-team-lead`

The clean split with the engineering-manager peer (per the chapter-01 table) is the single most under-exercised boundary in the staff-IC role. A worked example:

### Scenario — an L30 engineer is missing a promotion target

- The staff CV engineer notices the engineer's design-review one-pagers are weak on the eval + risk slice.
- **IC-lane response**: the staff engineer offers to walk the eval + risk craft in a mentorship series — 3 sessions, co-authoring Model Cards + register rows, writing feedback. Documents the growth plan.
- **Handoff to manager**: writes the engineering manager one paragraph — *"L30 engineer X has a specific technical-growth gap on eval-and-risk craft; I am running a 3-session mentorship; here is the plan + the measurement at 3 months."*
- The manager now owns the performance conversation + the career conversation; the staff engineer owns the technical work.

### Scenario — an L30 engineer is burning out on their project

- **Not in the IC lane**. The staff engineer may notice; the correct action is to **hand the signal to the manager**, not to run the career conversation themselves. The manager owns scope, headcount, burnout mitigation, scope-shifts.
- Over-reaching into the manager's lane here erodes the manager's working relationship with the engineer and leaves the manager blind-sided when they are asked to sign-off on a scope-change the staff engineer already negotiated. Don't.

### Scenario — hiring loop

- **IC-lane response**: the staff engineer is the technical interviewer. They author the hiring-bar notes ("this is the technical bar for an L30 CV engineer at this org"), they design the technical loop, they debrief on technical signal.
- **Manager-lane response**: the engineering manager owns the hiring decision + the comp offer + the team-fit conversation + the onboarding.

The clean split is **learnable, not obvious**. Chapter 06 names it because the staff CV engineer transitioning from L30 to L40 almost always has to learn it under fire.

## Common failure modes to prevent

1. **The "staff engineer-as-shadow-manager" failure.** The staff engineer runs 1:1s about career growth, drafts performance reviews, has the comp conversation. Within 6 months the engineering manager either disengages or quits; the staff engineer is now a de-facto people manager without the training, the headcount authority, or the HR support. Prevention: **the boundary table from chapter 01** is lived; the staff engineer flags the manager-gap to their own manager rather than filling it.
2. **The "promotion rubric nobody uses" failure.** The rubric is authored, filed, forgotten. Promotions happen on vibes. Prevention: **the rubric is loaded into the calibration meeting agenda**; packets reference it; growth plans cite it.
3. **The "mentor who does the work" failure.** The staff engineer writes the design doc "to help"; the L30 is relieved; the growth does not happen. Prevention: **the L30 writes; the staff engineer edits and reviews**. Co-authoring is reserved for very specific craft transfers, not for the general case.
4. **The "paper-reading group that only the staff engineer presents" failure.** The chair rotation does not rotate because the staff engineer is "more efficient." The L30s do not grow the triage skill. Prevention: **the rotation is enforced from the first month** (chapter 03); the staff engineer sits in the audience, not at the whiteboard.
5. **The "promotion packet without technical-bar input" failure.** The engineering manager authors the packet; the staff engineer is not asked; the technical bar drifts away from the rubric. Prevention: **the staff engineer's technical-bar input is a required artefact in every CV-track promotion packet**; the engineering manager treats it as a block if missing.

## The shipping artefact — the rubric + the design-review template + the mentorship-cadence template

The exercise (exercise-05) produces three artefacts:

1. **The CV-engineer promotion rubric** — L20 → L40, five dimensions, per-level descriptors, calibration notes, ladder-neighbour and principal-boundary callouts.
2. **The design-review one-pager template + the reviewing-lens checklist** — concrete enough for an L30 to pick up and use without further instruction.
3. **The mentorship-cadence template** — the growth-plan artefact + the calibration-meeting agenda + the boundary-to-manager cheat-sheet.

All three plug directly into the CV organisation's operating cadence. The rubric sits next to the engineering-manager's performance review instrument; the design-review template sits next to the organisation's code-review guidelines; the mentorship-cadence template is the staff engineer's own operating playbook.

## Summary

- The staff CV engineer's single highest-leverage activity is **raising the level of the L25–L30 CV engineers below them**, in the IC lane — code review, design review, probe assignments, writing feedback, paper-reading chair rotation, growth plans.
- The IC lane is distinct from the engineering-manager lane ([`ai-infra-team-lead`](../../../ai-infra-team-lead-learning/), peer, level 40); the chapter-01 boundary table is lived in every scenario — the staff engineer does not run career conversations, performance reviews, hiring decisions, headcount, PIPs.
- **Design review** is the highest-signal mentorship surface — a weekly cadence, a standard one-pager, a staff-engineer reviewing lens that reads for problem clarity, alternatives realness, eval pre-specification, deployment realism, risk-register implications, boundary cleanliness.
- The **promotion rubric** is the artefact: L20 → L40 across five dimensions (CV craft; engineering practice; scope + impact; collaboration + communication; program leadership + mentorship), with per-level descriptors, calibration-meeting operation, ladder-neighbour and principal-boundary callouts.
- **Calibration + growth-plan artefacts** operationalise the rubric; the staff engineer owns the technical-bar input into every promotion packet but not the decision.
- Next: this is the final chapter of the module — the exercises compose the five artefacts (roadmap, cadence, briefing pack, risk register, promotion rubric) that mark the staff seat.
