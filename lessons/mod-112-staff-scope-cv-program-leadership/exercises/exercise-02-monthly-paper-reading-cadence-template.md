# exercise-02: Monthly Paper-Reading Cadence Template

**Estimated effort:** 2 hours.

## Objective

Author the **cadence operating template** for the monthly CV paper-reading group a staff CV engineer runs for their organisation. The deliverable is a two-to-three-page template another CV organisation (or the next staff engineer taking over) can adopt as the starting point, plus one **fully worked example** showing the cadence running for one real month on recent arXiv / conference material. This exercises chapter 03 end-to-end and composes with the roadmap from exercise-01 (so the roadmap-input loop connects to a real roadmap row).

## Prerequisites

- Chapters 01 + 03 of this module.
- Exercise-01 complete (or a defensible placeholder roadmap with at least one real row) — so the roadmap-input loop has a target to feed.
- Familiarity with the five venues ([CVPR](https://cvpr.thecvf.com/) / [ICCV](https://iccv.thecvf.com/) / [ECCV](https://eccv.ecva.net/) / [NeurIPS](https://neurips.cc/) / [ICLR](https://iclr.cc/)) + arXiv cs.CV + [Hugging Face Daily Papers](https://huggingface.co/papers) as the primary reading channels.

## Problem statement

### Part 1 — the cadence operating template

Author `01_template/` as the reusable template a next staff engineer would adopt:

- `README.md` — a one-page intro: who runs the group, who reads, how often, what the deliverables of each meeting are.
- `monthly_agenda.md` — the per-meeting agenda template (pre-read schedule; in-meeting agenda with timings per chapter 03; post-meeting responsibilities of the chair).
- `triage_note_template.md` — the pre-read triage note format: problem, technique, delta, production caveats (compute / data / licensing / reproducibility), roadmap-recommendation line. The chapter-03 "~150-word triage note per paper" format.
- `quarterly_changelog_template.md` — the four-section changelog format (technique shifts; production-impact items; handoff items; industry-direction asks) with blank example entries.
- `roadmap_input_ticket_template.md` — the ticket template a chair opens when a paper proposes a roadmap move (title + paper link + 3-line summary + proposed action + named probe owner + probe scope / duration + pass bar).
- `chair_rotation_and_responsibilities.md` — who chairs when, what the chair owns, how the rotation hands off to L30 engineers as a growth opportunity (per [chapter 06](../06-mentorship-and-promotion-rubric.md)).
- `venue_scope_and_handoff_rules.md` — which venues / arXiv categories are in scope; how papers that belong primarily to a peer track (fine-tuning technique shifts, VLM / agent shifts, infrastructure shifts, security shifts) get flagged over the fence rather than kept inside the CV group.

The template is **a toolkit**, not a prescription. A cadence running out of this template in a different organisation can adjust the meeting length, the number of readers, the specific peer tracks named — but the shape is invariant.

### Part 2 — one fully worked month

Author `02_worked_month_YYYY_MM/` (e.g., `02_worked_month_2026_11/`) using the template in Part 1:

- `pre_read_list.md` — the chair's curated list of 3–5 real papers (from the last 4 weeks of arXiv cs.CV + [Hugging Face Daily Papers](https://huggingface.co/papers) + conference acceptances at the time you run the exercise). Mark 1–2 as "deep read", the rest as "scan + discuss". Each entry has a 1-line "why this made the list" note.
- `triage_notes/paper_01.md` ... `paper_05.md` — the pre-read triage notes for each paper, in the Part-1 format. **Based on the papers' actual abstracts + figures + results tables**; no fabrication.
- `meeting_notes.md` — the record of the (hypothetical) meeting: who presented, what the discussion raised, what the roadmap-recommendation line is for each paper, the changelog-capture line.
- `follow_up_tickets/ticket_01.md` ... — one roadmap-input ticket per paper that produces a proposed roadmap move (zero is a legitimate outcome if no paper this month proposed a move; two or three is a normal busy month).

The worked month must cite real papers — no inventing abstracts or results. If you cannot verify a claim, write `<!-- needs-research: ... -->` rather than guessing.

### Part 3 — the quarterly changelog, worked

Author `03_quarterly_changelog_YYYY_Q#.md` — the changelog covering the quarter your worked month sits in (so if the worked month is 2026-11, the changelog covers 2026-Q4). Use the Part-1 template. Draw from the worked month + public macro moves in the field for the other two months of the quarter (well-known model releases, well-documented SOTA shifts).

The changelog has four sections per chapter 03:

1. Technique shifts (1–2 sentences per shift, linked to the most relevant real paper / release).
2. Production-impact items (what moves on the roadmap — explicit row IDs from exercise-01 or placeholders if you've not completed exercise-01).
3. Handoff items (named to the correct peer track with a one-line description).
4. Industry-direction asks (named decisions deferred up to [`principal-ml-engineer`](../../../principal-ml-engineer-learning/) or the VP).

### Part 4 — the reading-group operating audit

Author `04_operating_audit.md` — a self-critique of whether the cadence as designed actually survives real failure modes:

- **Chair rotation**: does the template name who rotates when, so the first time the staff engineer takes PTO the group still meets?
- **Hype-paper discipline**: does the triage rubric name the 2–4 week lag rule for hype papers (chapter 03) so you do not put a one-week-old paper on the roadmap?
- **Peer-handoff rules**: when a paper is primarily fine-tuning craft, does the template route it to [`fine-tuning-engineer`](../../../fine-tuning-engineer-learning/) rather than keep it inside the CV group?
- **Decision discipline**: does every meeting end with a recorded changelog line + a decision (even if the decision is "no action")?
- **Mono-venue blindness**: are [NeurIPS](https://neurips.cc/) and [ICLR](https://iclr.cc/) in scope (they must be; VLM + diffusion + foundation-model work lives there), plus the vertical venues ([MICCAI](https://miccai.org/), [IROS](https://www.ieee-ras.org/) / [ICRA](https://www.ieee-ras.org/), [IGARSS](https://www.ieee-igarss.org/), [SIGGRAPH](https://www.siggraph.org/)) in the vertical-relevant months?

Each failure mode gets a one-sentence check against the template + one-sentence note if the check reveals a gap.

## Requirements

1. **The template folder (Part 1)** with the 7 named files, each usable without further editing.
2. **The worked-month folder (Part 2)** with 3–5 real papers (real arXiv IDs or venue references), triage notes grounded in actual paper content, meeting notes, and 0–3 follow-up tickets.
3. **The quarterly changelog (Part 3)** with all four sections populated, cross-linked to the roadmap from exercise-01 (or a placeholder row).
4. **The operating audit (Part 4)** checking 5+ failure modes with pass/fail + remediation note.

## Starter guidance

- **Pick a real month, not a hypothetical.** Running the worked part on actual recent papers forces you to encounter real production-caveats (licensing hard-stops, non-reproducibility, compute-prohibitive recipes) rather than clean hypotheticals. If a paper is bad for the triage rubric, that itself is the lesson.
- **Keep the triage notes short.** The chapter-03 target is ~150 words per paper. If your notes balloon into 500-word summaries, the discipline is not transferring; rewrite tighter.
- **Honesty about roadmap impact.** Most papers do not change the roadmap. A worked month where 4 out of 5 papers have "roadmap recommendation: no action" is a healthy outcome; a worked month where every paper triggers a roadmap move is a signal the rubric is too lenient.
- **Hype-paper discipline is the hardest part.** The exercise is to practice saying "this is interesting but we wait 4 weeks for community reimplementation before putting it on the roadmap" — even when the paper is exciting. Pin the 2–4 week lag rule into the template and honour it.
- **Peer-handoff rules are a specific anti-pattern.** It is tempting for a CV group to absorb everything CV-adjacent. The correct discipline is to cite the boundary: a fine-tuning-recipe paper belongs to [`fine-tuning-engineer`](../../../fine-tuning-engineer-learning/); an eval-methodology paper belongs to [`model-evaluation-engineer`](../../../model-evaluation-engineer-learning/); a VLM-as-tool-for-agent paper belongs to [`senior-agentic-ai-engineer`](../../../senior-agentic-ai-engineer-learning/). Practice the handoff in the worked month.
- **Rotate the chair.** Even in a solo-author exercise, name the rotation plan + the handoff responsibilities so the template is portable to an actual group.

## Acceptance criteria

A reviewer can:

1. Open the template folder and run their own monthly reading group for a different CV organisation using only the files you wrote — no coaching required.
2. Open the worked-month folder and read any triage note in 60 seconds; verify the triage follows the chapter-03 format.
3. Open the quarterly changelog and name, in one sentence each, the quarter's three biggest technique shifts.
4. Read the operating audit and understand which failure mode the template is weakest against + what the gap-closing fix would be.
5. Trace at least one follow-up ticket from paper → triage note → meeting discussion → ticket → proposed roadmap row (in exercise-01 or a placeholder).

Self-check: hand the template folder to a colleague who has never seen chapter 03 and ask *"run the first meeting of your group using these templates, 2 weeks from now; walk me through what you will do on day 1, day 7, day 14, and the meeting day."* If they cannot walk the plan, the template is not yet self-serve.

## Stretch goals

- **Full year cadence**: extend the quarterly changelog to a full 4-quarter projection (even in sketch form) showing how the cadence weaves against the annual conference calendar (CVPR June, ECCV/ICCV October, NeurIPS December, ICLR April/May, plus vertical venues).
- **Peer-track cadence composition**: if your organisation has a parallel [`fine-tuning-engineer`](../../../fine-tuning-engineer-learning/) reading group, a parallel [`ai-infra-performance`](../../../ai-infra-performance-learning/) reading group, etc., author a one-page coordination note on how the CV cadence hands papers over and receives papers from them.
- **Growth-opportunity mapping**: for the chair rotation, map which L30 engineer (hypothetical names are fine) chairs which month and which rubric-growth-dimension (per [chapter 06](../06-mentorship-and-promotion-rubric.md)) each rotation serves.
- **Cadence post-mortem drill**: imagine the cadence has been running for 9 months and 3 of the follow-up probes produced no actionable result. Author the post-mortem — what does that signal about the triage rubric, what adjustment do you make.
- **Invite-the-right-readers discipline**: for each worked-month paper, name which L25–L30 engineers you would invite specifically (by the role lens relevant — e.g., "the VLM paper invites the two engineers who own the production VLM pipeline"). Not everyone every time.
