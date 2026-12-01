# Resources for mod-108-cv-evaluation-robustness-and-safety

Curated references for the chapters and exercises in this module. Grouped by topic; each entry includes what to read it for.

## The governance framing (chapter 01)

- [NIST AI Risk Management Framework 1.0 (2023)](https://www.nist.gov/itl/ai-risk-management-framework). The GOVERN / MAP / MEASURE / MANAGE loop the module fits inside.
- [NIST AI RMF Playbook](https://airc.nist.gov/AI_RMF_Knowledge_Base/Playbook). Operational detail for AI RMF.
- [NIST AI 600-1 — Generative AI Profile (2024)](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf). The AI RMF profile for generative CV.
- [ISO/IEC 42001 — AI Management Systems (2023)](https://www.iso.org/standard/81230.html). The ISO-track AI-governance standard.
- [ISO/IEC 23894 — AI Risk Management (2023)](https://www.iso.org/standard/77304.html). Companion to 42001.
- [EU AI Act (Regulation (EU) 2024/1689)](https://artificialintelligenceact.eu/). The EU regulatory framework; Annex III lists high-risk use cases.
- [UK AI Safety Institute](https://www.gov.uk/government/organisations/ai-safety-institute) and its [Inspect eval framework](https://inspect.ai-safety-institute.org.uk/). UK-side governance + eval tooling.
- [OECD AI Principles (2024 update)](https://oecd.ai/en/ai-principles). International reference framework.
- [Partnership on AI — Responsible Practices](https://partnershiponai.org/resources/). Cross-industry framings.

## Detection, segmentation, tracking metrics (chapter 02)

### Detection + instance seg

- Lin, Maire, Belongie, Hays, Perona, Ramanan, Dollár, Zitnick — [Microsoft COCO: Common Objects in Context (ECCV 2014, arXiv:1405.0312)](https://arxiv.org/abs/1405.0312). AP protocol and `pycocotools`.
- Everingham, Van Gool, Williams, Winn, Zisserman — [The Pascal Visual Object Classes Challenge (IJCV 2010)](https://link.springer.com/article/10.1007/s11263-009-0275-4). AP_50 convention origin.
- Gupta, Dollár, Girshick — [LVIS (CVPR 2019, arXiv:1908.03195)](https://arxiv.org/abs/1908.03195). Long-tail AP_r/c/f.
- Kuznetsova et al. — [Open Images V7 (IJCV 2020, arXiv:1811.00982)](https://arxiv.org/abs/1811.00982). Hierarchy + group-of + verified-negatives.
- Dollár, Wojek, Schiele, Perona — [Pedestrian Detection: A Benchmark (CVPR 2009)](https://doi.org/10.1109/CVPR.2009.5206631). Recall-at-FPPI convention.
- Simonelli, Bulo, Porzi, López-Antequera, Kontschieder — [Disentangling Monocular 3D Object Detection (ICCV 2019, arXiv:1905.12365)](https://arxiv.org/abs/1905.12365). KITTI 40-point AP protocol.

### Segmentation

- Zhou, Zhao, Puig, Fidler, Barriuso, Torralba — [ADE20K (CVPR 2017, arXiv:1608.05442)](https://arxiv.org/abs/1608.05442). mIoU benchmark.
- Cordts, Omran, Ramos, Rehfeld, Enzweiler, Benenson, Franke, Roth, Schiele — [Cityscapes (CVPR 2016, arXiv:1604.01685)](https://arxiv.org/abs/1604.01685). Urban-driving benchmark.
- Cheng, Girshick, Dollár, Berg, Kirillov — [Boundary IoU (CVPR 2021, arXiv:2103.16562)](https://arxiv.org/abs/2103.16562). Boundary-aware segmentation metric.
- Kirillov, He, Girshick, Rother, Dollár — [Panoptic Segmentation (CVPR 2019, arXiv:1801.00868)](https://arxiv.org/abs/1801.00868). PQ = SQ × RQ.

### Tracking

- Bernardin, Stiefelhagen — [Evaluating Multiple Object Tracking Performance / CLEAR MOT metrics (EURASIP 2008)](https://link.springer.com/article/10.1155/2008/246309). MOTA / MOTP.
- Ristani, Solera, Zou, Cucchiara, Tomasi — [Performance Measures for Multi-Camera MOT / IDF1 (ECCV 2016 WS, arXiv:1609.01775)](https://arxiv.org/abs/1609.01775).
- Luiten, Osep, Dendorfer, Torr, Geiger, Leal-Taixé, Leibe — [HOTA (IJCV 2020, arXiv:2009.07736)](https://arxiv.org/abs/2009.07736). DetA + AssA tracking metric.
- [MOTChallenge](https://motchallenge.net/) and its metric definitions.

### Pose

- Andriluka, Pishchulin, Gehler, Schiele — [2D Human Pose Estimation (CVPR 2014, arXiv:1312.4659)](https://arxiv.org/abs/1312.4659). PCK metric.

### 3D (deferred to mod-104 / mod-110)

- [nuScenes detection metric (NDS)](https://www.nuscenes.org/object-detection) and [nuscenes-devkit](https://github.com/nutonomy/nuscenes-devkit).
- [Waymo Open Dataset challenge metric (APH)](https://waymo.com/open/challenges/).
- [KITTI evaluation code](https://www.cvlibs.net/datasets/kitti/eval_object.php).

### Reference-implementation libraries

- [`pycocotools`](https://github.com/cocodataset/cocoapi). Reference detection / seg / keypoints evaluator.
- [`panopticapi`](https://github.com/cocodataset/panopticapi). Reference panoptic evaluator.
- [`lvis-api`](https://github.com/lvis-dataset/lvis-api). LVIS evaluator.
- [`TrackEval` (Luiten)](https://github.com/JonathonLuiten/TrackEval). MOT evaluator (HOTA / MOTA / IDF1).
- [`torchmetrics.detection`](https://lightning.ai/docs/torchmetrics/stable/detection/mean_average_precision.html). Lightning-maintained metric suite.
- [`torchmetrics.segmentation`](https://lightning.ai/docs/torchmetrics/stable/segmentation/). Segmentation companion.
- [`mmdet.evaluation`](https://mmdetection.readthedocs.io/en/latest/api.html) and [`mmsegmentation.evaluation`](https://mmsegmentation.readthedocs.io/en/latest/api.html). OpenMMLab evaluators.

## Generative-image + video + VLM metrics (chapter 03)

### Generative image — distribution metrics

- Heusel, Ramsauer, Unterthiner, Nessler, Hochreiter — [GANs Trained by a Two Time-Scale Update Rule / FID (NeurIPS 2017, arXiv:1706.08500)](https://arxiv.org/abs/1706.08500).
- Bińkowski, Sutherland, Arbel, Gretton — [Demystifying MMD GANs / KID (ICLR 2018, arXiv:1801.01401)](https://arxiv.org/abs/1801.01401).
- Salimans, Goodfellow, Zaremba, Cheung, Radford, Chen — [Inception Score (NIPS 2016, arXiv:1606.03498)](https://arxiv.org/abs/1606.03498).
- Barratt, Sharma — [A Note on the Inception Score (arXiv:1801.01973)](https://arxiv.org/abs/1801.01973). Caveats.
- Kynkäänniemi, Karras, Laine, Lehtinen, Aila — [Improved Precision and Recall (NeurIPS 2019, arXiv:1904.06991)](https://arxiv.org/abs/1904.06991). Fidelity vs diversity decomposition.
- Parmar, Zhang, Zhu — [Clean-FID (CVPR 2022, arXiv:2104.11222)](https://arxiv.org/abs/2104.11222). Preprocessing-hygiene paper.
- [`clean-fid`](https://github.com/GaParmar/clean-fid). Reference FID / KID implementation.
- [`torch-fidelity`](https://github.com/toshas/torch-fidelity). Alternative FID / KID / IS / PR implementation.
- [`pytorch-fid`](https://github.com/mseitzer/pytorch-fid). Historical pyFID; superseded by clean-fid for new work.

### Prompt alignment

- Hessel, Holtzman, Forbes, Le Bras, Choi — [CLIPScore (EMNLP 2021, arXiv:2104.08718)](https://arxiv.org/abs/2104.08718).
- Agarwal, Krueger, Clark, Radford, Kim, Brundage — [Evaluating CLIP (arXiv:2108.02818)](https://arxiv.org/abs/2108.02818). CLIP's inherited biases.
- Ghosh, Hajishirzi, Schmidt — [GenEval (NeurIPS 2023, arXiv:2310.11513)](https://arxiv.org/abs/2310.11513) and [GitHub](https://github.com/djghosh13/geneval). Compositional T2I eval.
- Huang, Xie, Zhang et al. — [T2I-CompBench (NeurIPS 2023, arXiv:2307.06350)](https://arxiv.org/abs/2307.06350) and [GitHub](https://github.com/Karine-Huang/T2I-CompBench).
- Hu, Chen, Huang, Wang, Liu, Xue, Chao, Wu, Chen — [ELLA / DPG-Bench (arXiv:2403.05135)](https://arxiv.org/abs/2403.05135). Dense-prompt T2I eval.
- Lu, Lu, Wu, Liu, Chen, Chen — [EvalMuse-40K (NeurIPS 2024, arXiv:2412.18150)](https://arxiv.org/abs/2412.18150). Fine-grained T2I eval dataset.

### Human-preference proxies

- Kirstain, Polyak, Singer, Matiana, Penna, Levy — [Pick-a-Pic / PickScore (NeurIPS 2023, arXiv:2305.01569)](https://arxiv.org/abs/2305.01569).
- Wu, Hao, Zhang, Fan, Xia, Lai, Zhang, Yue, Li — [HPSv2 (arXiv:2306.09341)](https://arxiv.org/abs/2306.09341); [GitHub](https://github.com/tgxs002/HPSv2).
- Xu, Liu, Wu, Tong, Li, Ding, Tang, Dong — [ImageReward (NeurIPS 2023, arXiv:2304.05977)](https://arxiv.org/abs/2304.05977); [GitHub](https://github.com/THUDM/ImageReward).
- Zhang, Liu, Dong, Chen, Zhu, Liu, Qiao — [MPS (CVPR 2024, arXiv:2405.14705)](https://arxiv.org/abs/2405.14705).
- Otani, Togashi, Sawai, Ishigami, Nakashima, Rahtu, Heikkilä, Satoh — [Toward Verifiable and Reproducible Human Evaluation for T2I (CVPR 2023, arXiv:2304.01816)](https://arxiv.org/abs/2304.01816).

### Video generation

- Huang, Zhou, Wu, Han et al. — [VBench (CVPR 2024, arXiv:2311.17982)](https://arxiv.org/abs/2311.17982); [GitHub](https://github.com/Vchitect/VBench); [leaderboard](https://vchitect.github.io/VBench-project/).
- Unterthiner, van Steenkiste, Kurach, Marinier, Michalski, Gelly — [FVD (arXiv:1812.01717)](https://arxiv.org/abs/1812.01717).
- Carreira, Zisserman — [I3D / Quo Vadis (CVPR 2017, arXiv:1705.07750)](https://arxiv.org/abs/1705.07750). FVD backbone.
- Ke, Wang, Zhao, Zhu, Lu, Liu, Yang, Milanfar — [MUSIQ (arXiv:2108.05997)](https://arxiv.org/abs/2108.05997). Reference-free quality.

### VLM benchmarks

- Yue, Ni, Zhang, Zheng, Liu, Zhang, Stevens, Jiang, Ren, Sun, Wei et al. — [MMMU (CVPR 2024, arXiv:2311.16502)](https://arxiv.org/abs/2311.16502); [website](https://mmmu-benchmark.github.io/).
- Yue et al. — [MMMU-Pro (arXiv:2409.02813)](https://arxiv.org/abs/2409.02813).
- Liu, Duan, Zhang, Li, Zhang, Zhao, Yuan, Wang, He, Liu, Chen, Lin — [MMBench (ECCV 2024, arXiv:2307.06281)](https://arxiv.org/abs/2307.06281); [leaderboard](https://mmbench.opencompass.org.cn/).
- Li, Du, Zhou, Wang, Zhao, Wen — [POPE (EMNLP 2023, arXiv:2305.10355)](https://arxiv.org/abs/2305.10355); [GitHub](https://github.com/RUCAIBox/POPE).
- Fu, Chen, Mei, Wang, Peng, Lin, Qiu, Qiu, Chen, Sun, Ji — [MME (arXiv:2306.13394)](https://arxiv.org/abs/2306.13394).
- Li, Ge, Ge, Wang, Gao, Fu, Zhou, Qi, Zhao, Ye, Shan — [SEED-Bench (CVPR 2024, arXiv:2307.16125)](https://arxiv.org/abs/2307.16125); [GitHub](https://github.com/AILab-CVC/SEED-Bench).
- Tong, Liu, Wang, Fergus, LeCun, Xie — [MMVP / Eyes Wide Shut (CVPR 2024, arXiv:2401.06209)](https://arxiv.org/abs/2401.06209).
- Goyal, Khot, Summers-Stay, Batra, Parikh — [VQAv2 (CVPR 2017, arXiv:1612.00837)](https://arxiv.org/abs/1612.00837).
- Singh et al. — [TextVQA (CVPR 2019, arXiv:1904.08920)](https://arxiv.org/abs/1904.08920).
- Mathew, Karatzas, Jawahar — [DocVQA (WACV 2021, arXiv:2007.00398)](https://arxiv.org/abs/2007.00398).
- Masry et al. — [ChartQA (ACL 2022, arXiv:2203.10244)](https://arxiv.org/abs/2203.10244).
- Lu et al. — [MathVista (ICLR 2024, arXiv:2310.02255)](https://arxiv.org/abs/2310.02255).
- Yu et al. — [RefCOCO / RefCOCO+ / RefCOCOg (ECCV 2016, arXiv:1608.00272)](https://arxiv.org/abs/1608.00272).
- [`lmms-eval` (EvolvingLMMs-Lab)](https://github.com/EvolvingLMMs-Lab/lmms-eval). Unified VLM evaluator.
- [`VLMEvalKit` (open-compass)](https://github.com/open-compass/VLMEvalKit). Alternative VLM evaluator.
- [OpenVLM Leaderboard](https://rank.opencompass.org.cn/leaderboard-multimodal). OpenCompass-maintained.

### App-layer VLM eval (boundary to `ai-eval-engineer`)

- [DeepEval (Confident AI)](https://github.com/confident-ai/deepeval). App-layer eval + LLM-as-judge.
- [Promptfoo](https://www.promptfoo.dev/). Prompt-eval harness.
- [ragas](https://github.com/explodinggradients/ragas). RAG-eval harness (vision-RAG use cases).
- [LangSmith](https://docs.smith.langchain.com/). LangChain-adjacent app eval.
- [TruLens](https://www.trulens.org/). RAG / app observability.
- [`lm-eval-harness` (EleutherAI)](https://github.com/EleutherAI/lm-evaluation-harness). LLM eval framework; `lmms-eval` is its multimodal fork.
- [HELM (Stanford CRFM)](https://crfm.stanford.edu/helm/latest/). Holistic evaluation framework.

## Uncertainty, slices, significance, calibration (chapter 04)

### Bootstrap + statistical inference

- Efron, Tibshirani — [An Introduction to the Bootstrap (Chapman & Hall, 1993)](https://doi.org/10.1201/9780429246593). The canonical reference.
- Efron — [Better Bootstrap Confidence Intervals / BCa (JASA 1987)](https://doi.org/10.1080/01621459.1987.10478410).
- DeLong, DeLong, Clarke-Pepe — [Comparing Areas Under Correlated ROC Curves (Biometrics 1988)](https://doi.org/10.2307/2531595).
- Benjamini, Hochberg — [Controlling the False Discovery Rate (JRSS-B 1995)](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x).
- [`scipy.stats.bootstrap`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).
- [`statsmodels.stats`](https://www.statsmodels.org/stable/stats.html). McNemar, Wilcoxon, multiple-testing, inter-rater.
- [`roc_comparison` (yandexdataschool)](https://github.com/yandexdataschool/roc_comparison). DeLong implementation.

### Variance + reproducibility

- Bouthillier, Laurent, Vincent — [Unreproducible Research is Reproducible (ICML 2019)](https://proceedings.mlr.press/v97/bouthillier19a.html).
- Dodge, Gururangan, Card, Schwartz, Smith — [Show Your Work (EMNLP 2019, arXiv:1909.03004)](https://arxiv.org/abs/1909.03004).
- Jordan — [Calibrated Chaos (ICML 2024 WS, arXiv:2402.01522)](https://arxiv.org/abs/2402.01522).
- Pineau et al. — [ML Reproducibility Checklist (NeurIPS)](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf).
- Rolnick, Veit, Belongie, Shavit — [Deep Learning is Robust to Massive Label Noise (arXiv:1705.10694)](https://arxiv.org/abs/1705.10694).
- Northcutt, Athalye, Mueller — [Pervasive Label Errors in Test Sets (NeurIPS 2021, arXiv:2103.14749)](https://arxiv.org/abs/2103.14749).

### Calibration

- Guo, Pleiss, Sun, Weinberger — [On Calibration of Modern Neural Networks (ICML 2017, arXiv:1706.04599)](https://arxiv.org/abs/1706.04599). ECE + temperature scaling.
- Nixon, Dusenberry, Zhang, Jerfel, Tran — [Measuring Calibration in Deep Learning (CVPRW 2019, arXiv:1904.01685)](https://arxiv.org/abs/1904.01685). Adaptive binning.
- Küppers, Kronenberger, Shantia, Haselhoff — [Multivariate Calibration for Object Detection (CVPRW 2020, arXiv:2004.13278)](https://arxiv.org/abs/2004.13278).
- Brier — [Verification of Forecasts (Monthly Weather Review 1950)](https://doi.org/10.1175/1520-0493(1950)078%3C0001:VOFEIT%3E2.0.CO;2). Brier score.
- Niculescu-Mizil, Caruana — [Predicting good probabilities (ICML 2005)](https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf). Platt scaling, isotonic regression.
- Lakshminarayanan, Pritzel, Blundell — [Deep Ensembles (NeurIPS 2017, arXiv:1612.01474)](https://arxiv.org/abs/1612.01474). Ensemble calibration.
- [`netcal`](https://github.com/EFS-OpenSource/calibration-framework). Calibration framework with D-ECE.

## Corruption robustness + distribution shift (chapter 05)

### Synthetic corruptions

- Hendrycks, Dietterich — [Benchmarking Neural Network Robustness / ImageNet-C (ICLR 2019, arXiv:1903.12261)](https://arxiv.org/abs/1903.12261).
- Hendrycks, Mu, Cubuk, Zoph, Gilmer, Lakshminarayanan — [AugMix (ICLR 2020, arXiv:1912.02781)](https://arxiv.org/abs/1912.02781). Training-side defence against corruption.
- Michaelis, Mitzkus, Geirhos, Rusak, Bringmann, Ecker, Bethge, Brendel — [Benchmarking Robustness in Object Detection / COCO-C (arXiv:1907.07484)](https://arxiv.org/abs/1907.07484).
- Zhang et al. — [A Generalized Robustness Benchmark for MOT (arXiv:2209.00188)](https://arxiv.org/abs/2209.00188).
- [`imagecorruptions` (Bethge Lab)](https://github.com/bethgelab/imagecorruptions). Corruption library.
- [ImageNet-C data on Zenodo](https://zenodo.org/records/2235448).
- [Hendrycks robustness repo](https://github.com/hendrycks/robustness). Reference data + baselines.

### Natural shifts

- Hendrycks, Zhao, Basart, Steinhardt, Song — [Natural Adversarial Examples / ImageNet-A (CVPR 2021, arXiv:1907.07174)](https://arxiv.org/abs/1907.07174); [GitHub](https://github.com/hendrycks/natural-adv-examples).
- Hendrycks, Basart, Mu, Kadavath, Wang, Dorundo, Desai, Zhu, Parajuli, Guo, Song, Steinhardt, Gilmer — [The Many Faces of Robustness / ImageNet-R (ICCV 2021, arXiv:2006.16241)](https://arxiv.org/abs/2006.16241); [GitHub](https://github.com/hendrycks/imagenet-r).
- Recht, Roelofs, Schmidt, Shankar — [Do ImageNet Classifiers Generalize to ImageNet? / ImageNet-V2 (ICML 2019, arXiv:1902.10811)](https://arxiv.org/abs/1902.10811).
- Barbu, Mayo, Alverio, Luo, Wang, Gutfreund, Tenenbaum, Katz — [ObjectNet (NeurIPS 2019)](https://papers.nips.cc/paper_files/paper/2019/hash/97af07a14cacba681feacf3012730892-Abstract.html); [dataset](https://objectnet.dev/).
- Taori, Dave, Shankar, Carlini, Recht, Schmidt — [Measuring Robustness to Natural Distribution Shifts (NeurIPS 2020, arXiv:2007.00644)](https://arxiv.org/abs/2007.00644). The ID-vs-OOD linear-gap regularity.
- Geirhos, Rubisch, Michaelis, Bethge, Wichmann, Brendel — [ImageNet-trained CNNs are biased toward texture (ICLR 2019, arXiv:1811.12231)](https://arxiv.org/abs/1811.12231).
- Wang, Han — [ImageNet-Sketch (NeurIPS 2019, arXiv:1905.13549)](https://arxiv.org/abs/1905.13549).

### Real-world shifts — WILDS

- Koh, Sagawa et al. — [WILDS (ICML 2021, arXiv:2012.07421)](https://arxiv.org/abs/2012.07421); [website](https://wilds.stanford.edu/); [GitHub](https://github.com/p-lambda/wilds).
- Sagawa, Koh, Lee, Gao, Xie, Shankar, Finn, Liang — [WILDS 2.0 (arXiv:2112.05090)](https://arxiv.org/abs/2112.05090). Unlabelled-OOD extension.
- Sagawa, Koh, Hashimoto, Liang — [GroupDRO (ICLR 2020, arXiv:1911.08731)](https://arxiv.org/abs/1911.08731).
- Arjovsky, Bottou, Gulrajani, Lopez-Paz — [Invariant Risk Minimization (arXiv:1907.02893)](https://arxiv.org/abs/1907.02893).
- Gulrajani, Lopez-Paz — [In Search of Lost Domain Generalization (ICLR 2021, arXiv:2007.01434)](https://arxiv.org/abs/2007.01434). Domain-level evaluation methodology.

### Out-of-distribution detection

- Hendrycks, Gimpel — [MSP OOD baseline (ICLR 2017, arXiv:1610.02136)](https://arxiv.org/abs/1610.02136).
- Liu, Wang, Owens, Li — [Energy-based OOD (NeurIPS 2020, arXiv:2010.03759)](https://arxiv.org/abs/2010.03759).
- Lee, Lee, Lee, Shin — [Mahalanobis-distance OOD (NeurIPS 2018, arXiv:1807.03888)](https://arxiv.org/abs/1807.03888).
- Liang, Li, Srikant — [ODIN (ICLR 2018, arXiv:1706.02690)](https://arxiv.org/abs/1706.02690).
- Zhang, Yang et al. — [OpenOOD (NeurIPS 2023, arXiv:2306.09301)](https://arxiv.org/abs/2306.09301); [GitHub](https://github.com/Jingkang50/OpenOOD).
- Sun, Guo, Li — [ReAct (NeurIPS 2021, arXiv:2111.12797)](https://arxiv.org/abs/2111.12797).
- Yang, Zhou, Li, Liu — [Generalized OOD Detection: A Survey (IJCV 2024, arXiv:2110.11334)](https://arxiv.org/abs/2110.11334).

### RobustBench

- Croce, Andriushchenko, Sehwag, Debenedetti, Flammarion, Chiang, Mittal, Hein — [RobustBench (NeurIPS 2021 D&B, arXiv:2010.09670)](https://arxiv.org/abs/2010.09670); [website](https://robustbench.github.io/); [GitHub](https://github.com/RobustBench/robustbench). Covers ImageNet-C track too.

## Adversarial robustness (chapter 06)

### Taxonomy + threat models

- [NIST AI 100-2e2023 — Adversarial Machine Learning (2024)](https://doi.org/10.6028/NIST.AI.100-2e2023). US federal canonical taxonomy.
- [MITRE ATLAS](https://atlas.mitre.org/) and the [ATLAS Navigator](https://mitre-atlas.github.io/atlas-navigator/).
- [OWASP ML Security Top 10](https://owasp.org/www-project-machine-learning-security-top-10/). Industry-side taxonomy.
- [OWASP LLM Top 10](https://owasp.org/www-project-top-10-for-large-language-model-applications/). LLM-adjacent; some crossover.

### Evasion attacks

- Goodfellow, Shlens, Szegedy — [FGSM / Explaining Adversarial Examples (ICLR 2015, arXiv:1412.6572)](https://arxiv.org/abs/1412.6572).
- Szegedy, Zaremba, Sutskever, Bruna, Erhan, Goodfellow, Fergus — [Intriguing Properties of Neural Networks (ICLR 2014, arXiv:1312.6199)](https://arxiv.org/abs/1312.6199). Adversarial-examples foundational.
- Madry, Makelov, Schmidt, Tsipras, Vladu — [PGD / Towards Deep Learning Models Resistant to Adversarial Attacks (ICLR 2018, arXiv:1706.06083)](https://arxiv.org/abs/1706.06083).
- Carlini, Wagner — [C&W Attack (S&P 2017, arXiv:1608.04644)](https://arxiv.org/abs/1608.04644).
- Croce, Hein — [AutoAttack (ICML 2020, arXiv:2003.01690)](https://arxiv.org/abs/2003.01690); [GitHub](https://github.com/fra31/auto-attack).
- Moosavi-Dezfooli, Fawzi, Frossard — [DeepFool (CVPR 2016, arXiv:1511.04599)](https://arxiv.org/abs/1511.04599).
- Andriushchenko, Croce, Flammarion, Hein — [Square Attack (ECCV 2020, arXiv:1912.00049)](https://arxiv.org/abs/1912.00049). Black-box.
- Ilyas, Engstrom, Athalye, Lin — [NES (ICML 2018, arXiv:1804.08598)](https://arxiv.org/abs/1804.08598). Black-box.
- Brendel, Rauber, Bethge — [Decision-Based / Boundary Attack (ICLR 2018, arXiv:1712.04248)](https://arxiv.org/abs/1712.04248).
- Carlini et al. — [On Evaluating Adversarial Robustness (arXiv:1902.06705)](https://arxiv.org/abs/1902.06705). Evaluation hygiene.
- Tramèr, Carlini, Brendel, Madry — [On Adaptive Attacks (NeurIPS 2020, arXiv:2002.08347)](https://arxiv.org/abs/2002.08347). Thirteen broken defences.

### Physical-world attacks

- Kurakin, Goodfellow, Bengio — [Adversarial Examples in the Physical World (ICLR 2017 WS, arXiv:1607.02533)](https://arxiv.org/abs/1607.02533).
- Eykholt, Evtimov, Fernandes, Li, Rahmati, Xiao, Prakash, Kohno, Song — [Robust Physical-World Attacks (CVPR 2018, arXiv:1707.08945)](https://arxiv.org/abs/1707.08945).
- Thys, Van Ranst, Goedemé — [Adversarial patches for person detection (CVPRW 2019, arXiv:1904.08653)](https://arxiv.org/abs/1904.08653).
- Athalye, Engstrom, Ilyas, Kwok — [EOT / Synthesizing Robust Adversarial Examples (ICML 2018, arXiv:1707.07397)](https://arxiv.org/abs/1707.07397).
- Brown, Mané, Roy, Abadi, Gilmer — [Adversarial Patch (NeurIPS 2017 WS, arXiv:1712.09665)](https://arxiv.org/abs/1712.09665).
- Zhao, Tian, Grosse, Lu, Papernot — [Seeing isn't Believing (CCS 2019)](https://doi.org/10.1145/3319535.3354259).
- Xie, Wang, Zhang, Zhou, Xie, Yuille — [DAG / Detection attacks (ICCV 2017, arXiv:1703.08603)](https://arxiv.org/abs/1703.08603).

### Poisoning / backdoors

- Gu, Dolan-Gavitt, Garg — [BadNets (arXiv:1708.06733)](https://arxiv.org/abs/1708.06733).
- Turner, Tsipras, Madry — [Clean-Label Backdoors (arXiv:1912.02771)](https://arxiv.org/abs/1912.02771).
- Shafahi, Huang, Najibi, Suciu, Studer, Dumitras, Goldstein — [Poison Frogs (NeurIPS 2018, arXiv:1804.00792)](https://arxiv.org/abs/1804.00792).
- Wang et al. — [Neural Cleanse (S&P 2019)](https://doi.org/10.1109/SP.2019.00031). Backdoor detection.
- Gao et al. — [STRIP (ACSAC 2019, arXiv:1902.06531)](https://arxiv.org/abs/1902.06531). Backdoor detection.
- Carlini et al. — [Poisoning Web-Scale Datasets is Practical (arXiv:2302.10149)](https://arxiv.org/abs/2302.10149).

### Privacy attacks

- Shokri, Stronati, Song, Shmatikov — [Membership Inference (S&P 2017, arXiv:1610.05820)](https://arxiv.org/abs/1610.05820).
- Fredrikson, Jha, Ristenpart — [Model Inversion (CCS 2015)](https://doi.org/10.1145/2810103.2813677).
- Tramèr, Zhang, Juels, Reiter, Ristenpart — [Model Extraction (USENIX Sec 2016, arXiv:1609.02943)](https://arxiv.org/abs/1609.02943).
- Zhu, Liu, Han — [Deep Leakage from Gradients (NeurIPS 2019, arXiv:1906.08935)](https://arxiv.org/abs/1906.08935).
- Carlini, Hayes, Nasr, Jagielski, Sehwag, Tramèr, Balle, Ippolito, Wallace — [Extracting Training Data from Diffusion Models (USENIX Sec 2023, arXiv:2301.13188)](https://arxiv.org/abs/2301.13188).

### Defences

- Madry et al. 2018 (above). PGD-adversarial training.
- Zhang, Yu, Jiao, Xing, El Ghaoui, Jordan — [TRADES (ICML 2019, arXiv:1901.08573)](https://arxiv.org/abs/1901.08573).
- Wong, Rice, Kolter — [FastAT (ICLR 2020, arXiv:2001.03994)](https://arxiv.org/abs/2001.03994).
- Cohen, Rosenfeld, Kolter — [Certified Robustness via Randomized Smoothing (ICML 2019, arXiv:1902.02918)](https://arxiv.org/abs/1902.02918).
- Salman, Li, Razenshteyn, Zhang, Zhang, Bubeck, Yang — [Provably Robust Deep Learning via Adversarially Trained Smoothed Classifiers (NeurIPS 2019, arXiv:1906.04584)](https://arxiv.org/abs/1906.04584).

### Attack-engine libraries

- Rauber, Brendel, Bethge — [Foolbox (SciPy 2017)](https://github.com/bethgelab/foolbox).
- Rauber, Zimmermann, Bethge, Brendel — [Foolbox Native (JOSS 2020)](https://joss.theoj.org/papers/10.21105/joss.02607).
- Nicolae et al. — [Adversarial Robustness Toolbox (ART) v1.0 (arXiv:1807.01069)](https://arxiv.org/abs/1807.01069); [GitHub](https://github.com/Trusted-AI/adversarial-robustness-toolbox).
- Papernot, McDaniel, Goodfellow, Fawzi, Patel et al. — [CleverHans (arXiv:1610.00768)](https://arxiv.org/abs/1610.00768); [GitHub](https://github.com/cleverhans-lab/cleverhans).
- Kim — [TorchAttacks (arXiv:2010.01950)](https://arxiv.org/abs/2010.01950); [GitHub](https://github.com/Harry24k/adversarial-attacks-pytorch).
- [`robustbench` (model zoo + AutoAttack runner)](https://github.com/RobustBench/robustbench).

## Demographic + fairness evaluation (chapter 07)

### NIST FRVT + biometrics

- [Face Recognition Vendor Test (FRVT)](https://pages.nist.gov/frvt/). The federal program.
- [FRVT Part 3 — Demographic Effects (NISTIR 8280, 2019)](https://doi.org/10.6028/NIST.IR.8280).
- [FRVT Part 2 — Identification Performance (NISTIR 8271, 2019)](https://doi.org/10.6028/NIST.IR.8271).
- [FRVT Quality Assessment (NIST FRVT Quality track)](https://pages.nist.gov/frvt/html/frvt_quality.html).
- [NIST Face Analysis Technology Evaluation (FATE)](https://pages.nist.gov/frvt/html/frvt_morph.html).

### Audits + foundational studies

- Buolamwini, Gebru — [Gender Shades (FAT* 2018)](http://proceedings.mlr.press/v81/buolamwini18a.html).
- Raji, Buolamwini — [Actionable Auditing (AIES 2019)](https://doi.org/10.1145/3306618.3314244).
- Wilson, Hoffman, Morgenstern — [Predictive Inequity in Object Detection (arXiv:1902.11097)](https://arxiv.org/abs/1902.11097).
- Zhao, Wang, Yatskar, Ordonez, Chang — [Men Also Like Shopping (EMNLP 2017, arXiv:1707.09457)](https://arxiv.org/abs/1707.09457).
- Shankar et al. — [No Classification Without Representation (NIPS 2017 WS)](https://arxiv.org/abs/1711.08536). Geographic skew in ImageNet.
- Prabhu, Birhane — [Large Image Datasets: a Pyrrhic Win (WACV 2021, arXiv:2006.16923)](https://arxiv.org/abs/2006.16923).
- Birhane, Prabhu, Kahembwe — [Multimodal datasets: misogyny, pornography, and malignant stereotypes (arXiv:2110.01963)](https://arxiv.org/abs/2110.01963).

### Formal fairness criteria

- Barocas, Hardt, Narayanan — [Fairness and Machine Learning (book, fairmlbook.org)](https://fairmlbook.org/).
- Hardt, Price, Srebro — [Equality of Opportunity (NeurIPS 2016, arXiv:1610.02413)](https://arxiv.org/abs/1610.02413).
- Chouldechova — [Fair prediction with disparate impact (Big Data 2017, arXiv:1703.00056)](https://arxiv.org/abs/1703.00056).
- Kleinberg, Mullainathan, Raghavan — [Inherent Trade-Offs (ITCS 2017, arXiv:1609.05807)](https://arxiv.org/abs/1609.05807).
- Pleiss, Raghavan, Wu, Kleinberg, Weinberger — [On Fairness and Calibration (NeurIPS 2017, arXiv:1709.02012)](https://arxiv.org/abs/1709.02012).
- Dwork, Hardt, Pitassi, Reingold, Zemel — [Fairness Through Awareness (ITCS 2012, arXiv:1104.3913)](https://arxiv.org/abs/1104.3913).

### Fairness datasets

- Karkkainen, Joo — [FairFace (WACV 2021, arXiv:1908.04913)](https://arxiv.org/abs/1908.04913); [GitHub](https://github.com/joojs/fairface).
- Morales, Fierrez, Vera-Rodriguez, Tolosana — [SensitiveNets / DiveFace (TPAMI 2020, arXiv:1902.00334)](https://arxiv.org/abs/1902.00334).
- Hazirbas, Bitton, Dolhansky, Pan, Gordo, Ferrer — [Casual Conversations v1 (arXiv:2104.02821)](https://arxiv.org/abs/2104.02821).
- [Casual Conversations v2 (arXiv:2303.04838)](https://arxiv.org/abs/2303.04838).
- Wang, Deng — [Mitigate Bias in Face Recognition / BUPT-Balancedface (CVPR 2020, arXiv:1911.10692)](https://arxiv.org/abs/1911.10692).
- [Monk Skin Tone Scale (Google)](https://skintone.google/).

### Generative fairness

- Luccioni, Akiki, Mitchell, Jernite — [Stable Bias (NeurIPS 2023 D&B, arXiv:2303.11408)](https://arxiv.org/abs/2303.11408).
- Bianchi, Kalluri, Durmus, Ladhak, Cheng, Nozza, Hashimoto, Jurafsky, Zou, Caliskan — [Stable Diffusion amplifies stereotypes (FAccT 2023, arXiv:2211.03759)](https://arxiv.org/abs/2211.03759).
- Cho, Zala, Bansal — [DALL-Eval (ICCV 2023, arXiv:2202.04053)](https://arxiv.org/abs/2202.04053).
- Zhang, Rastogi, Yona, Guo, Fitzgerald, Shokri, Mohamed, Liu, Binns, Drozdzal — [Auditing Image-based NSFW Classifiers (FAccT 2023)](https://doi.org/10.1145/3593013.3594088).

### Fairness tooling

- [IBM AIF360 (AI Fairness 360)](https://aif360.res.ibm.com/) and [GitHub](https://github.com/Trusted-AI/AIF360).
- [Microsoft Fairlearn](https://fairlearn.org/) and [GitHub](https://github.com/fairlearn/fairlearn).
- [What-If Tool (TensorBoard / Google)](https://pair-code.github.io/what-if-tool/).
- [`cleanlab` fairness module](https://docs.cleanlab.ai/).
- [Aequitas (DSSG)](https://github.com/dssg/aequitas).

### Regulatory context

- [EU AI Act (Regulation 2024/1689)](https://artificialintelligenceact.eu/). Annex III lists high-risk use cases.
- [NIST AI RMF MEASURE 2.11 — Fairness & Bias](https://airc.nist.gov/AI_RMF_Knowledge_Base/Playbook/Measure/MEASURE_2/MEASURE_2.11).
- [NIST SP 1270 — Towards a Standard for Identifying and Managing Bias in AI (2022)](https://doi.org/10.6028/NIST.SP.1270).
- [NYC Local Law 144 (Automated Employment Decision Tools, 2023)](https://www.nyc.gov/site/dca/about/automated-employment-decision-tools.page).
- [California AB 2930](https://leginfo.legislature.ca.gov/faces/billNavClient.xhtml?bill_id=202320240AB2930). Automated decision tools.
- [Illinois HB 3773](https://ilga.gov/legislation/BillStatus.asp?DocNum=3773&GAID=17&DocTypeID=HB&LegID=&SessionID=112&GA=103).
- [Colorado SB 24-205](https://leg.colorado.gov/bills/sb24-205). Consumer protections for AI.

## Model cards + dataset cards + risk register (chapter 08)

### Model cards

- Mitchell, Wu, Zaldivar, Barnes, Vasserman, Hutchinson, Spitzer, Raji, Gebru — [Model Cards (FAT* 2019, arXiv:1810.03993)](https://arxiv.org/abs/1810.03993).
- [Hugging Face Model Cards](https://huggingface.co/docs/hub/model-cards).
- [Google Model Card Toolkit](https://github.com/tensorflow/model-card-toolkit).
- McMillan-Major, Osei, Rodriguez, Ammanamanchi, Gehrmann, Jernite — [Reusable Templates for Documenting Datasets and Models (ACL 2021 WS, arXiv:2108.07374)](https://arxiv.org/abs/2108.07374).
- [HELM Model Cards (Stanford CRFM)](https://crfm.stanford.edu/helm/latest/).

### Dataset cards + datasheets

- Gebru, Morgenstern, Vecchione, Vaughan, Wallach, Daumé III, Crawford — [Datasheets for Datasets (CACM 2021, arXiv:1803.09010)](https://arxiv.org/abs/1803.09010).
- Bender, Friedman — [Data Statements for NLP (TACL 2018)](https://aclanthology.org/Q18-1041/).
- Holland, Hosny, Newman, Joseph, Chmielinski — [Dataset Nutrition Labels (arXiv:1805.03677)](https://arxiv.org/abs/1805.03677); [datanutrition.org](https://datanutrition.org/).
- [Hugging Face Dataset Cards](https://huggingface.co/docs/hub/datasets-cards).
- [MLCommons Croissant](https://github.com/mlcommons/croissant). Machine-readable JSON-LD.
- Martin, Waldman — [Datasheets for ML Teams (arXiv:2303.17128)](https://arxiv.org/abs/2303.17128).
- Mitchell, Luccioni, Lambert, Gerchick, McMillan-Major, Ozoani, Rajani, Thrush, Jernite, Kiela — [Measuring Data (arXiv:2212.05129)](https://arxiv.org/abs/2212.05129).

### Risk register + AI risk management

- [NIST AI RMF 1.0](https://www.nist.gov/itl/ai-risk-management-framework).
- [NIST AI RMF Playbook](https://airc.nist.gov/AI_RMF_Knowledge_Base/Playbook).
- [ISO/IEC 42001 — AI Management Systems (2023)](https://www.iso.org/standard/81230.html).
- [ISO/IEC 23894 — AI Risk Management (2023)](https://www.iso.org/standard/77304.html).
- [MITRE AI Assurance Engineering Body of Knowledge](https://www.mitre.org/sites/default/files/2023-02/PR-22-3410-MITRE-AI-Assurance.pdf).
- [Google SAIF — Secure AI Framework](https://safety.google/cybersecurity-advancements/saif/).

## Peer-track and internal cross-references

- [mod-101 — role and perception-stack architecture](../mod-101-cv-role-and-perception-stack-architecture/).
- [mod-103 — detection / segmentation / tracking](../mod-103-detection-segmentation-tracking-production/). Supplies the models for chapter 02.
- [mod-104 — 3D / NeRF / Gaussian splatting](../mod-104-3d-vision-nerf-and-gaussian-splatting/). 3D detection metrics live there.
- [mod-105 — vision-language models](../mod-105-vision-language-and-multimodal-models/). Supplies the VLMs for chapter 03.
- [mod-106 — generative vision + diffusion](../mod-106-generative-vision-and-diffusion/). Supplies the generators for chapter 03.
- [mod-107 — CV data engineering + synthetic data](../mod-107-cv-data-engineering-and-synthetic-data/). Supplies slice definitions, Datasheets, and the eval-slice / deployment-gate / monitoring contracts.
- [mod-109 — compression + edge deployment](../mod-109-cv-model-compression-and-edge-deployment/). Downstream; evaluates compressed-model fidelity.
- [mod-110 — perception for autonomous systems](../mod-110-perception-for-autonomous-systems/). Downstream; robustness at AV depth.
- [mod-111 — CV verticals (medical / geospatial / industrial)](../mod-111-cv-verticals-medical-geospatial-industrial/). Downstream; vertical-specific robustness + fairness.
- [mod-112 — staff scope / program leadership](../mod-112-staff-scope-cv-program-leadership/). Downstream; portfolio-level governance consumes model cards + risk-register packets.
- `model-evaluation-engineer` (peer, level 30). Benchmark / statistical / calibration methodology depth.
- `ai-risk-engineer` (peer, level 25). Enterprise risk register.
- `ai-eval-engineer` (peer, level 30). App-layer VLM / agentic eval harness.
- `ai-infra-mlops` (peer, level 25). Eval runner + deployment gate.
