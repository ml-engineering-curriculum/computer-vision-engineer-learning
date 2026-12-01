# EU AI Act Biometric Regulation and the `ai-governance-analyst` Handoff

## Why this matters

The [EU AI Act](https://eur-lex.europa.eu/eli/reg/2024/1689/oj) ([Regulation (EU) 2024/1689](https://eur-lex.europa.eu/eli/reg/2024/1689/oj), entered into force August 2024, with staggered applicability through 2027) is the first comprehensive AI regulation globally and the first where **biometric CV applications are specifically called out** at every layer of the risk framework: prohibited practices in Article 5, high-risk classification in Article 6 + Annex III, technical-documentation requirements in Annex IV, conformity-assessment procedures in Articles 43 and 48, transparency obligations in Article 50, post-market monitoring in Article 72, enforcement + penalties in Chapter XII.

A CV engineer building a biometric or human-centric vision product that touches the EU market is working under this regulation **regardless of where the product is built**. Non-EU-based providers are subject to the AI Act when their system is placed on the EU market, when its output is used in the EU, or when the provider has established a representative. The practical implication is that most biometric CV products shipped globally get the AI Act treatment as the strictest common denominator.

This chapter does not replace a dedicated AI-Act compliance program — that sits with [`ai-governance-analyst`](../../../ai-governance-analyst-learning/) (peer, level 15). It covers the CV-engineer-specific slice: what the Act prohibits in biometrics (Article 5), what it classifies as high-risk (Article 6 + Annex III), what technical evidence the ML engineer authors (Annex IV), and the consumption contract with `ai-governance-analyst` who owns the surrounding compliance program.

The chapter is EU-focused because the AI Act is where the biometric regulation is most comprehensive and most ML-specific; US state biometric laws ([BIPA (Illinois)](https://www.ilga.gov/legislation/ilcs/ilcs3.asp?ActID=3004), [CUBI (Texas)](https://statutes.capitol.texas.gov/Docs/BC/htm/BC.503.htm), [MyHealthMyData (Washington)](https://www.atg.wa.gov/my-health-my-data-act)) and UK / Canada / Brazil regimes are cited where they diverge.

## The AI Act's risk framework

The Act categorises AI systems into four tiers by risk:

1. **Prohibited practices (Article 5)** — flat-out forbidden. No conformity-assessment path. Deployment is unlawful.
2. **High-risk (Article 6 + Annex III)** — permitted with extensive obligations: risk-management system, data-governance, technical documentation (Annex IV), transparency, human oversight, accuracy / robustness / cybersecurity requirements, quality-management system, conformity assessment, CE marking, registration in the EU AI database, post-market monitoring.
3. **Limited-risk (Article 50)** — permitted with transparency obligations (user must know they are interacting with AI; AI-generated or AI-manipulated content must be labelled).
4. **Minimal-risk** — permitted without additional obligations.

Biometric CV sits in tiers 1 and 2. The practitioner must know which bucket the system falls into **before** training, because the implications are architecture-shaping.

## Article 5 — the prohibited practices

Article 5 of the AI Act lists AI practices that are **forbidden** in the EU. Several target biometrics directly. The biometric-relevant prohibitions:

### Real-time remote biometric identification (RBI) in publicly accessible spaces

[Article 5(1)(h)](https://artificialintelligenceact.eu/article/5/) prohibits the use of "real-time" remote biometric identification systems in publicly accessible spaces for the purpose of law enforcement, **except** in strictly defined cases:

- The targeted search for specific victims of certain crimes (abduction, trafficking in human beings, sexual exploitation; missing persons).
- The prevention of a specific, substantial, and imminent threat to the life or physical safety of persons or a genuine and present threat of a terrorist attack.
- The localisation or identification of a person suspected of having committed certain specified criminal offences (listed in [Annex II](https://artificialintelligenceact.eu/annex/2/)).

Even where the exception applies, the use is subject to:
- Prior authorisation from a judicial or independent administrative authority (except in duly justified urgent situations where it can be post-hoc).
- A fundamental-rights impact assessment.
- Notification to the market-surveillance authority.
- Member state's national law implementing the Article (member states can also simply forbid the use in their national law — several have indicated intent to).

**For a CV engineer**: real-time face recognition deployed as a public-space identification system is **prohibited in the EU** outside this narrow law-enforcement exception. Commercial applications (retail loss-prevention identification in a shopping street, concert-venue watchlisting of attendees arriving in the plaza, transit-system identification of passengers in a station open to the general public) are not covered by the exception. The engineering consequence: **don't build it for the EU**, and if the same product is used elsewhere, the architecture must be able to turn off the capability per jurisdiction.

"Real-time" is defined in [Article 3(42)](https://artificialintelligenceact.eu/article/3/) as capturing + comparing + identifying without significant delay — essentially live-camera + live-match. "Post" RBI (comparing against footage already stored) is not prohibited by 5(1)(h) but is high-risk under Annex III (see below).

"Publicly accessible space" means any physical space accessible to the public, regardless of ownership (shopping centres, railway stations, airports, streets, public squares, plazas). It includes privately owned spaces to which the public has general access.

### Biometric categorisation inferring sensitive attributes

[Article 5(1)(g)](https://artificialintelligenceact.eu/article/5/) prohibits placing on the market, putting into service, or using biometric categorisation systems that categorise individually natural persons based on their biometric data to **deduce or infer their race, political opinions, trade-union membership, religious or philosophical beliefs, sex life or sexual orientation**. (Narrow exception: labelling or filtering of lawfully-acquired biometric datasets, and categorisation of biometric data in the area of law enforcement, is permitted subject to safeguards.)

**For a CV engineer**: systems that attempt to infer those attributes from a face image are **prohibited regardless of claimed accuracy**. Products pitching "race / ethnicity / religion / political-affiliation / sexual-orientation estimation from facial features" cannot be sold in the EU. The practical consequence: when a customer requests one of these features — most often by indirection ("demographic analytics", "customer segmentation") — the CV engineer refuses to build the prohibited sub-feature and routes the ask through the governance peer.

Sex / age estimation is **not** on the prohibited list; it is permitted but is a high-risk application under Annex III if used in a high-risk context.

### Emotion recognition in workplaces and educational institutions

[Article 5(1)(f)](https://artificialintelligenceact.eu/article/5/) prohibits placing on the market, putting into service, or using AI systems to infer emotions of a natural person in the areas of **workplace and education institutions**, except in the cases where the use of the AI system is intended for medical or safety reasons.

**For a CV engineer**: emotion-recognition CV deployed for workplace monitoring (attention tracking, burnout detection, meeting-engagement analysis) or in educational institutions (student engagement / cheating detection) is **prohibited** regardless of accuracy or intent. "Medical or safety reasons" is a narrow exception — a fatigue-detection safety system in a commercial-vehicle driver's cabin arguably qualifies; a general office engagement tool does not.

Emotion recognition outside workplaces / schools is **not** prohibited but is high-risk under Annex III when used in contexts covered by the Annex (law enforcement, migration, border control, administration of justice, etc.).

### Untargeted scraping of facial images

[Article 5(1)(e)](https://artificialintelligenceact.eu/article/5/) prohibits the use of AI systems that create or expand facial-recognition databases through the **untargeted scraping of facial images from the internet or CCTV footage**.

**For a CV engineer**: training a face-recognition model on scraped web images for commercial deployment is a legal risk under this provision in the EU, independent of the GDPR arguments against the same practice. The practical consequence: training datasets must have documented licensing + consent provenance; retraining on web-scraped faces is not defensible.

### Other Article 5 prohibitions (brief)

- Subliminal / purposefully manipulative techniques causing significant harm.
- Exploiting vulnerabilities of specific groups (age, disability, social / economic situation) causing significant harm.
- "Social scoring" by public authorities.
- Predictive policing based solely on profiling.

These touch CV only indirectly; `ai-governance-analyst` owns the mapping of the full Article 5 list to the organisation's product portfolio.

## Article 6 and Annex III — high-risk classification

[Article 6 + Annex III](https://artificialintelligenceact.eu/annex/3/) list the specific **high-risk applications** that trigger the full AI-Act obligation set. For biometric CV, three Annex III entries are the usual triggers:

### Annex III(1) — Biometrics

Three sub-categories, all of which are high-risk:

- **(a) Remote biometric identification systems** (except for pure biometric verification, i.e., 1:1 matching to confirm a natural person is who they claim to be). Covers both real-time (when permitted under Article 5's narrow exception) and post RBI.
- **(b) AI systems intended to be used for biometric categorisation**, according to sensitive or protected attributes or characteristics based on the inference of those attributes or characteristics (where not already prohibited under Article 5).
- **(c) AI systems intended to be used for emotion recognition** (where not already prohibited under Article 5).

**Scope.** A watchlist system for a private commercial deployment that is not in a publicly-accessible space (e.g., an industrial facility's perimeter) is **not** prohibited by Article 5(1)(h) but **is** high-risk under Annex III(1)(a). A fatigue-detection emotion system in a commercial vehicle's cabin is not prohibited by Article 5(1)(f) (safety exception) but **is** high-risk under Annex III(1)(c). A 1:1 verification system for access control at a corporate door is **not** classified as "remote biometric identification" under the Act's definitions and is **not** high-risk under this entry — but may fall under other GDPR / local-law obligations.

### Annex III(5) — Access to and enjoyment of essential private and public services

Covers systems used to evaluate creditworthiness / credit scores (indirectly relevant if biometric data is an input), systems used by public authorities for assessing eligibility for benefits, systems for prioritisation of emergency services dispatch.

Relevant to biometric CV when identification / verification gates access to essential services (benefits-office identity verification, emergency-response triage).

### Annex III(6) — Law enforcement

Covers systems used for risk assessments of natural persons by law enforcement authorities, polygraph / emotion / deception systems, systems to detect "deep fakes" to law-enforcement standard, biometric evidence evaluation.

Relevant to biometric CV when the deployment context is law enforcement. Narrower scope than Annex III(1)(a) but overlapping.

### Annex III(7) — Migration, asylum, border-control management

Covers biometric identification at border crossings, lie-detection / risk assessment of migrants, examination of asylum applications.

Relevant to biometric CV deployed at border controls — a face-matching system at a border crossing is high-risk.

### Annex III(8) — Administration of justice and democratic processes

Covers systems to assist judicial authorities, systems used for influencing elections.

CV-relevant when a system assists judicial decision-making (biometric identification of defendants / witnesses in courts).

## Obligations for high-risk CV systems — what the CV engineer authors

The full obligation set is extensive ([Articles 8–17](https://artificialintelligenceact.eu/chapter/3/section/2/) + implementing documentation in Annexes IV, VI–VIII). The CV engineer's authored slice:

### Risk-management system ([Article 9](https://artificialintelligenceact.eu/article/9/))

A continuous, iterative process throughout the system's lifecycle, documented. For CV:

- **Known and reasonably foreseeable risks** — a list of failure modes. The CV engineer's input: the mod-108 chapter 08 failure-mode catalogue, updated per release. Specific biometric categories: demographic error-rate differentials; adversarial / spoofing attacks; environmental corruption; cross-camera degradation.
- **Residual risk estimation** — informed by per-slice error-rate measurements.
- **Risk-mitigation measures** — technical (confidence thresholding, cascade models, human-in-the-loop requirements) and procedural (operator training, access controls).
- **Testing against the identified risks** — the mod-108 chapters 04 + 05 + 06 + 07 evidence maps directly: per-slice CIs, corruption robustness, adversarial robustness, demographic fairness.

### Data and data governance ([Article 10](https://artificialintelligenceact.eu/article/10/))

Training, validation, and testing data sets subject to appropriate data governance and management practices. For CV:

- **Relevant design choices** — the Datasheet-for-Datasets from [mod-107 chapter 06](../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md).
- **Collection + preparation processes** — provenance, labelling protocol, pre-processing.
- **Examination in view of possible biases** — the mod-108 chapter 07 NIST FRVT-style per-demographic + per-site audit.
- **Identification of relevant data gaps** — the gap-analysis section of the Datasheet.
- **Processing of special-category personal data** — biometric data is [GDPR Article 9](https://gdpr.eu/article-9-processing-special-categories-of-personal-data-proh/) special-category data; the data-governance layer must document the lawful basis (Article 9(2) legal grounds — explicit consent, employment-law / substantial-public-interest lawful bases, etc.).

**Article 10(3)** specifically requires that training / validation / test datasets be "**relevant, sufficiently representative, free of errors and complete**" with respect to the intended purpose. "Sufficiently representative" is the biometric fairness floor — a training set under-representing a demographic is an Article-10 non-compliance.

### Technical documentation ([Article 11](https://artificialintelligenceact.eu/article/11/) + [Annex IV](https://artificialintelligenceact.eu/annex/4/))

Annex IV lists the technical documentation required. For an ML-engineer-authored CV slice, the relevant Annex IV sections are:

- **General description of the system** — intended purpose, deployment context.
- **Detailed description of the elements of the system and of the process for its development** — including data, architecture, training methodology, hyperparameters, metrics, computational resources.
- **Information about the monitoring, functioning and control of the system** — accuracy, robustness, cybersecurity metrics, limitations, foreseeable unintended outcomes, user-facing instructions.
- **A detailed description of the risk-management system** per Article 9.
- **A description of relevant changes made to the system through its lifecycle** — the version-management evidence.
- **A list of harmonised standards applied in full or in part** + a general description of any alternative solution adopted.
- **A copy of the EU declaration of conformity** per Article 47.
- **A detailed description of the system in place to evaluate the AI system's performance in the post-market phase** — monitoring + drift detection + change-control.

The CV engineer **produces the evidence**; `ai-governance-analyst` **structures it into the Annex IV dossier** + writes the compliance-narrative portions + handles the conformity-assessment procedural steps.

### Record-keeping ([Article 12](https://artificialintelligenceact.eu/article/12/))

High-risk systems must enable automatic logging of events ("logs") appropriate to the intended purpose, for traceability throughout the lifecycle. For CV: inference request → prediction → operator decision (where applicable) → timestamp → model version → data version. The log-retention schema is an engineering artefact.

### Transparency and provision of information ([Article 13](https://artificialintelligenceact.eu/article/13/))

Instructions for use and user-facing transparency. The CV engineer's input: the Model Card + the known-failure-mode catalogue + the recommended operating-point information.

### Human oversight ([Article 14](https://artificialintelligenceact.eu/article/14/))

Human-oversight design. For biometric identification systems, specifically:

**Article 14(5)**: "For high-risk AI systems referred to in point 1(a) of Annex III, the measures referred to in paragraph 3 shall be such as to ensure that, in addition, no action or decision is taken by the deployer on the basis of the identification resulting from the system unless this has been separately verified and confirmed by at least two natural persons with the necessary competence, training and authority."

**The two-person rule** — a biometric identification system covered by Annex III(1)(a) cannot drive an action without two-person human verification. The architectural implication is the operator-in-the-loop UX from chapter 06, with a **mandatory second-reviewer step for any action**. Narrow exception under Article 14(5): the two-person requirement does not apply to AI systems used in law enforcement, migration, border control, or asylum where applicable Union or national law considers that it would be disproportionate.

### Accuracy, robustness and cybersecurity ([Article 15](https://artificialintelligenceact.eu/article/15/))

Appropriate levels of accuracy, robustness, and cybersecurity, and consistent performance throughout the lifecycle. Specifically:

- **Robustness against errors + faults + inconsistencies within the system or environment** — the mod-108 chapter 05 corruption-robustness suite.
- **Protection against attempts to alter its use, outputs or performance** — the mod-108 chapter 06 adversarial-robustness suite + security practices.
- **Declared levels of accuracy and metrics** — the eval report with explicit metrics + confidence intervals + operating points.

The quantified performance claims the organisation makes are **the declared levels of accuracy** under Article 15; mis-stating them is a material compliance issue.

### Quality management system ([Article 17](https://artificialintelligenceact.eu/article/17/))

Providers of high-risk AI systems must have a QMS. The CV engineer's artefacts land inside it; the QMS itself is owned by the organisation's compliance / quality function.

## Conformity assessment and CE marking

Articles 43 + 47 + 48 cover the conformity assessment procedure, EU declaration of conformity, and CE marking for high-risk AI systems. For biometric systems (Annex III(1)) the default is **conformity assessment based on internal control** ([Annex VI](https://artificialintelligenceact.eu/annex/6/)) if the provider has applied harmonised standards or common specifications; otherwise, **notified-body assessment** ([Annex VII](https://artificialintelligenceact.eu/annex/7/)) is required.

The practical consequence for the CV engineer: whether or not a notified-body audit is in scope depends on standards conformance. [Harmonised standards for the AI Act are under development](https://ec.europa.eu/growth/single-market/european-standards/harmonised-standards_en); until published, most high-risk systems will need notified-body assessment unless the provider is operating under a well-documented internal-control regime.

## Transparency obligations under Article 50

Independent of the high-risk tier, [Article 50](https://artificialintelligenceact.eu/article/50/) imposes transparency obligations on certain AI systems:

- **Interaction with AI**: natural persons must be informed they are interacting with an AI system (Article 50(1)).
- **Emotion recognition / biometric categorisation**: deployers must inform the natural persons exposed to such a system (Article 50(3)) — **in addition to GDPR obligations**.
- **AI-generated or manipulated image / audio / video content** (deep-fakes): must be labelled (Article 50(4)).
- **AI-generated text published for public-interest matters**: must be labelled unless human-reviewed under editorial responsibility.

For biometric CV, Article 50(3) adds a signage / notification requirement when the system is deployed — a CCTV camera running emotion recognition must have a notice informing passers-by, on top of the GDPR notification requirement.

## Post-market monitoring, incidents, and penalties

- **Post-market monitoring system** ([Article 72](https://artificialintelligenceact.eu/article/72/)) — ongoing collection + analysis of performance data in actual operating conditions, feeding back into the risk-management system. For CV, the monitoring signals from the Model Card + drift-detection infrastructure are the engineering input.
- **Serious-incident reporting** ([Article 73](https://artificialintelligenceact.eu/article/73/)) — incidents resulting in death, serious damage to health or safety, or widespread infringement of fundamental rights must be reported to market-surveillance authorities within 15 days (immediately for most serious).
- **Penalties** ([Article 99](https://artificialintelligenceact.eu/article/99/)) — up to €35 million or 7% of worldwide annual turnover for Article 5 violations; up to €15 million or 3% for other obligation breaches; up to €7.5 million or 1% for misleading information to authorities.

The penalty scale is intentionally GDPR-comparable; AI-Act compliance is a board-level risk, not a technical choice.

## Who owns what — the `ai-governance-analyst` consumption contract

The division of labour between the CV engineer and `ai-governance-analyst` (peer, level 15) for a biometric CV product:

### What the CV engineer authors

- **The ML-engineering evidence slice** — the ten-section folder from chapter 03's medical SaMD example, re-shaped for the biometric context:
  - Classification of the system against Articles 5 / 6 + Annex III (as a CV-engineering input; the legal determination is the governance analyst's).
  - Data governance Article 10 evidence: Datasheet with biometric demographics breakdown.
  - Article 15 evidence: accuracy / robustness / cybersecurity measurements.
  - Article 9 evidence: residual-risk measurements + mitigations.
  - NIST FRVT reporting from chapter 06 + [mod-108 chapter 07](../mod-108-cv-evaluation-robustness-and-safety/07-demographic-fairness-and-nist-frvt.md).
  - Model Card specifically covering the biometric intended use.
  - Monitoring + change-control plan (Article 72).
- **The human-oversight engineering** — operator-in-the-loop architecture; specifically the two-person-verification support for Annex III(1)(a) systems.
- **Known-failure-mode catalogue** including biometric-specific modes (spoofing, adversarial, demographic).
- **Technical input to the risk register** — the mod-108 chapter 08 handoff format.
- **Record-keeping / logging schema** — the per-inference log structure + retention knobs.
- **A refusal to build the prohibited Article-5 practices** when asked.

### What `ai-governance-analyst` authors

- **The Article 5 / Article 6 legal classification** — the formal legal determination of which article applies, informed by the CV engineer's technical input.
- **The Annex IV technical-documentation dossier** — assembling the CV engineer's evidence slice into the Annex-IV-conformant structure with the compliance-narrative sections.
- **The fundamental-rights impact assessment** ([Article 27](https://artificialintelligenceact.eu/article/27/) for deployers of high-risk systems in specific contexts).
- **The conformity-assessment pathway choice** (internal control vs notified body) + engagement with the notified body.
- **The EU AI database registration** (Article 49 — for high-risk systems on Annex III).
- **The quality-management system documentation** (Article 17) at the organisation level.
- **The post-market monitoring program at the governance level** — the engineering signals feed into it; the governance analyst designs the overall program.
- **Serious-incident reporting** (Article 73) — the governance analyst handles the regulator interaction; the CV engineer supplies the technical analysis.
- **The AI-Act × GDPR × member-state law × sectoral regulation (MDR, etc.) overall map** — the matrix is complex and is the governance analyst's.
- **The transparency obligations implementation** (Article 50) — signage, notices, consent collection; the CV engineer supplies the "this system does X" description.

### The consumption contract — the handoff shape

The CV engineer delivers an **ML-engineering evidence folder** structured similarly to chapter 03's medical folder, with the biometric-specific adaptations. The folder is self-describing — the governance analyst opens `00_index.md`, finds pointers to each AI-Act article's evidence section, and uses them to author the Annex IV dossier.

The handoff is **not** "please comply with the AI Act." It is: "here is the evidence that discharges the Article 9 / 10 / 13 / 14 / 15 obligations; here is the risk classification I have assessed as high-risk Annex III(1)(a); here is the known-failure-mode catalogue; here is the monitoring plan; the determination, the Annex IV, the FRIA, the registration, and the regulator interaction are yours."

### Where the two roles interact closely

- **Article 5 classification calls** — when a feature could be a prohibited practice under one reading and permitted high-risk under another, the governance analyst makes the determination with the CV engineer's technical input. The failure mode is the engineer shipping before the determination is made and the determination later going against the shipped feature.
- **Fundamental-rights impact assessment** — the FRIA (for deployers of certain high-risk systems in certain contexts) is the governance analyst's authored document, but the biometric-specific risks are inputs from the CV engineer.
- **Notified-body interaction** — when a notified body is involved, the governance analyst leads the interaction; the CV engineer attends to defend technical measurements.
- **Post-market incident response** — the governance analyst communicates with regulators; the CV engineer runs the technical root-cause analysis and provides remediation options.

## The equivalent / adjacent regimes — know enough to cite

Non-EU regimes that touch biometric CV:

- **GDPR** ([Regulation (EU) 2016/679](https://gdpr.eu/)) — biometric data is [Article 9 special-category personal data](https://gdpr.eu/article-9-processing-special-categories-of-personal-data-proh/); processing requires one of the ten lawful bases (explicit consent is the most common; others include substantial-public-interest + employment law). Data-protection impact assessment (DPIA; Article 35) is required for most biometric processing. GDPR applies alongside the AI Act in the EU.
- **Illinois Biometric Information Privacy Act (BIPA)** ([740 ILCS 14](https://www.ilga.gov/legislation/ilcs/ilcs3.asp?ActID=3004)) — the strictest US state biometric law; private right of action; statutory damages; prior-written-consent requirement; multiple settlements in the hundreds of millions. **If the deployed product covers Illinois, BIPA compliance is a first-order engineering concern.**
- **Texas Capture or Use of Biometric Identifier (CUBI)** — informed-consent + retention-limit requirements; enforcement by the state AG.
- **Washington My Health My Data Act** — broader health-data scope but includes biometrics; private right of action.
- **Various state privacy laws** — California, Colorado, Virginia, Connecticut, Utah, and others have biometric-specific provisions within broader privacy statutes.
- **UK** — [UK GDPR + Data Protection Act 2018](https://www.gov.uk/data-protection); [Biometrics and Surveillance Camera Commissioner](https://www.gov.uk/government/organisations/biometrics-and-surveillance-camera-commissioner); emerging UK AI framework is principles-based rather than AI-Act-style prescriptive.
- **Canada** — [PIPEDA](https://www.priv.gc.ca/en/privacy-topics/privacy-laws-in-canada/the-personal-information-protection-and-electronic-documents-act-pipeda/); [Bill C-27 AIDA](https://www.ourcommons.ca/DocumentViewer/en/44-1/bill/C-27/first-reading) under consideration.
- **Brazil** — [LGPD](https://www.gov.br/anpd/pt-br/english) biometric provisions; proposed AI bill.
- **China** — [Personal Information Protection Law (PIPL)](http://www.npc.gov.cn/englishnpc/c23934/202112/1abd8829788946ecab270e469b13c39c.shtml); specific biometric regulations under the Cyberspace Administration of China.

The staff-altitude practice: know enough to flag the applicable regime to the governance analyst; do not try to be the lawyer.

## Working checklist — the engineer's pre-ship questions

Before shipping a biometric or human-centric CV system, the CV engineer should be able to answer each with "yes, here":

- [ ] Have we classified this system against Articles 5 / 6 + Annex III with `ai-governance-analyst`?
- [ ] Is anything about this system prohibited under Article 5 (real-time RBI in public spaces for LE; biometric categorisation inferring sensitive attributes; emotion recognition in workplaces/schools; untargeted facial scraping)?
- [ ] If Annex III(1)(a): does the operator-in-the-loop design implement the two-person human verification required by Article 14(5)?
- [ ] Is the training-dataset Datasheet (per mod-107 chapter 06) complete, with biometric demographics breakdown + licensing + consent provenance?
- [ ] Is the NIST FRVT-style per-demographic report (per mod-108 chapter 07) produced + pinned to a specific operating point?
- [ ] Is the Article 15 accuracy / robustness / cybersecurity evidence produced (mod-108 chapters 04 / 05 / 06)?
- [ ] Is the Article 9 residual-risk measurement + mitigation plan drafted?
- [ ] Is the Article 72 post-market monitoring plan drafted?
- [ ] Is the Article 12 record-keeping schema designed and the retention policy documented?
- [ ] Has the Article 50 transparency obligation been considered (signage, user-facing notification)?
- [ ] Is the known-failure-mode catalogue current (per mod-108 chapter 08)?
- [ ] Have we flagged applicable US state biometric laws (BIPA especially) + the GDPR Article 9 lawful basis to the governance analyst?

If any answer is "no" or "I don't know", the system is not ready to ship to the EU market.

## Summary

- The EU AI Act is the first comprehensive AI regulation globally; biometric CV applications are specifically called out at every layer (Articles 5, 6, 10, 14, 15, 50, 72, 99 + Annexes III, IV).
- Four Article-5-prohibited biometric practices: real-time remote biometric identification in public spaces (outside narrow LE exception); biometric categorisation inferring sensitive attributes; emotion recognition in workplaces + schools; untargeted web-scraping of facial images. Don't build these for the EU.
- Annex III classifies non-prohibited biometric identification, categorisation, and emotion recognition as **high-risk** — triggering the full obligation set across Articles 8–17: risk management, data governance, technical documentation, record-keeping, transparency, human oversight (with a two-person rule for Annex III(1)(a)), accuracy / robustness / cybersecurity, QMS.
- The CV engineer authors the **ML-engineering evidence slice**, structured similarly to chapter 03's medical SaMD folder but mapped to AI-Act articles instead of GMLP principles. The slice feeds into `ai-governance-analyst`'s Annex IV dossier + risk classification + conformity-assessment + FRIA + registration.
- The handoff contract to `ai-governance-analyst` (peer, level 15) is explicit: engineer authors evidence; analyst authors Annex IV dossier + FRIA + legal classification + notified-body interaction + post-market program + regulator-facing communication.
- Adjacent regimes to know enough to cite: GDPR Article 9 (biometric = special-category); Illinois BIPA; Texas CUBI; Washington MyHealthMyData; UK GDPR; Canadian PIPEDA + AIDA; Brazilian LGPD; Chinese PIPL. The staff-altitude practice is to flag applicability; the governance analyst + legal handle compliance.
- The pre-ship checklist is the operational artefact: a small set of yes/no questions that gate release to the EU market.
- End of module: the artefacts from chapters 01–07 compose into the vertical-package for one of the three verticals, ready to feed [mod-112](../mod-112-staff-scope-cv-program-leadership/)'s portfolio-level program framing and [project-103](../../projects/project-103-end-to-end-vertical-perception-system/)'s end-to-end vertical-package composition.
