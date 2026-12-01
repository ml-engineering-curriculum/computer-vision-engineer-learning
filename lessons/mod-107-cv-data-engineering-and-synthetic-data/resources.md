# Resources for mod-107-cv-data-engineering-and-synthetic-data

Curated references for the chapters and exercises in this module. Grouped by topic; each entry includes what to read it for.

## The data-centric framing (chapter 01)

- Sambasivan, Kapania, Highfill, Akrong, Paritosh, Aroyo — ["Everyone wants to do the model work, not the data work": Data Cascades in High-Stakes AI (CHI 2021)](https://research.google/pubs/everyone-wants-to-do-the-model-work-not-the-data-work-data-cascades-in-high-stakes-ai/). The failure mode the module exists to prevent.
- Sorscher, Geirhos, Shekhar, Ganguli, Morcos — [Beyond neural scaling laws: beating power law scaling via data pruning (NeurIPS 2022, arXiv:2206.14486)](https://arxiv.org/abs/2206.14486). Why subset selection is a scaling-law-level win.
- Birodkar, Mobahi, Bengio — [Semantic Redundancies in Image-Classification Datasets: The 10% You Don't Need (arXiv:1901.11409)](https://arxiv.org/abs/1901.11409). ImageNet is more redundant than you'd think.
- Paullada, Raji, Bender, Denton, Hanna — [Data and its (dis)contents (Patterns 2021, arXiv:2012.05345)](https://arxiv.org/abs/2012.05345). The critical-perspective on dataset practice.
- [The Data-Centric AI initiative (Landing AI)](https://landing.ai/data-centric-ai/). Field framing + case studies.
- [DataPerf (MLCommons, NeurIPS 2023)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/bd0bd0eaa5cdb5b2eefd15ef4f8b0cfe-Abstract-Datasets_and_Benchmarks.html). The benchmarks movement for data-centric work.

## Labelling platform, ontology, inter-rater agreement (chapter 02)

### Platforms

- [Label Studio (HumanSignal)](https://labelstud.io/) and [GitHub](https://github.com/HumanSignal/label-studio). Open-source generalist.
- [CVAT](https://www.cvat.ai/) and [GitHub](https://github.com/cvat-ai/cvat). The autonomous-systems default; strong video + lidar.
- [Scale AI](https://scale.com/) and [Scale Nucleus](https://scale.com/nucleus). Managed-workforce + dataset-management plane.
- [Roboflow](https://roboflow.com/). Small-to-medium team flywheel.
- [V7 Labs](https://www.v7labs.com/), [Encord](https://encord.com/), [SuperAnnotate](https://www.superannotate.com/), [SuperVisely](https://supervisely.com/), [Hasty.ai / CloudFactory](https://hasty.ai/), [Labelbox](https://labelbox.com/). The commercial-landscape surround.
- [Appen](https://appen.com/), [iMerit](https://imerit.net/), [Playment (Telus)](https://www.telusinternational.com/), [TaskUs](https://www.taskus.com/). Managed-workforce vendors.

### Ontology and labelling-practice references

- Gebru, Morgenstern, Vecchione, Vaughan, Wallach, Daumé III, Crawford — [Datasheets for Datasets (CACM 2021, arXiv:1803.09010)](https://arxiv.org/abs/1803.09010). The governance artefact; also chapter 06.
- Yang, Qinami, Fei-Fei, Deng, Russakovsky — [Towards Fairer Datasets: Filtering and Balancing the ImageNet People Subtree (FAccT 2020, arXiv:1912.07726)](https://arxiv.org/abs/1912.07726). Ontology-fairness failures.
- Prabhu, Birhane — [Large image datasets: A pyrrhic win for computer vision? (WACV 2021, arXiv:2006.16923)](https://arxiv.org/abs/2006.16923). Audits of ImageNet / Tiny Images / Open Images.
- Northcutt, Athalye, Mueller — [Pervasive Label Errors in Test Sets (NeurIPS 2021, arXiv:2103.14749)](https://arxiv.org/abs/2103.14749). The state of label noise on benchmarks.
- Bertinetto, Mueller, Tertikas, Samangooei, Lord — [Making Better Mistakes (CVPR 2020, arXiv:1912.09393)](https://arxiv.org/abs/1912.09393). Hierarchical-ontology training signal.

### Inter-rater agreement

- Cohen — "A Coefficient of Agreement for Nominal Scales" (Educational and Psychological Measurement, 1960). The κ paper.
- Krippendorff — ["Computing Krippendorff's Alpha-Reliability" (U. Penn Annenberg, 2011)](https://repository.upenn.edu/asc_papers/43/). Multi-rater α.
- Landis, Koch — "The Measurement of Observer Agreement for Categorical Data" (Biometrics, 1977). The κ interpretation rules of thumb.
- [`scikit-learn.metrics.cohen_kappa_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html) and [`statsmodels.stats.inter_rater`](https://www.statsmodels.org/stable/stats.html#inter-rater-reliability).
- [`krippendorff` (PLN-FING)](https://github.com/pln-fing-udelar/fast-krippendorff). Fast Krippendorff's α.

### Label quality + model-in-the-loop

- Northcutt, Jiang, Chuang — [Confident Learning (JAIR 2021, arXiv:1911.00068)](https://arxiv.org/abs/1911.00068). The theory behind `cleanlab`.
- [`cleanlab`](https://github.com/cleanlab/cleanlab). Open-source label-error-detection library.
- Kirillov, Mintun, Ravi, Mao, Rolland, Gustafson, Xiao, Whitehead, Berg, Lo, Dollár, Girshick — [Segment Anything (ICCV 2023, arXiv:2304.02643)](https://arxiv.org/abs/2304.02643). Pre-label-and-correct segmentation.
- Ravi, Gabeur, Hu, Hu, Ryali, et al. — [SAM 2 (arXiv:2408.00714)](https://arxiv.org/abs/2408.00714). SAM for images and video.
- [Autodistill](https://autodistill.github.io/autodistill/). Pre-label via large VLMs.

### Standards / benchmarks to be aware of

- [COCO annotation format + evaluation](https://cocodataset.org/#format-data). The industry-default detection annotation schema.
- [KITTI object-detection benchmark](https://www.cvlibs.net/datasets/kitti/eval_object.php) and the `truncated / occluded` schema it originated.
- [nuScenes](https://www.nuscenes.org/) and [nuScenes dev-kit](https://github.com/nutonomy/nuscenes-devkit).
- [BDD100K](https://bdd-data.berkeley.edu/) and [GitHub](https://github.com/bdd100k/bdd100k).

## Active learning (chapter 03)

### Foundations

- Settles — [Active Learning Literature Survey (U. Wisconsin TR 2009)](https://minds.wisconsin.edu/handle/1793/60660). The landscape before deep AL.
- Houlsby, Huszár, Ghahramani, Lengyel — [Bayesian Active Learning for Classification and Preference Learning (arXiv:1112.5745)](https://arxiv.org/abs/1112.5745). BALD, originally.
- Gal, Ghahramani — [Dropout as a Bayesian Approximation (ICML 2016, arXiv:1506.02142)](https://arxiv.org/abs/1506.02142). MC-dropout.
- Gal, Islam, Ghahramani — [Deep Bayesian Active Learning with Image Data (ICML 2017, arXiv:1703.02910)](https://arxiv.org/abs/1703.02910). BALD + MC-dropout + CV.

### Batch / diversity-aware

- Kirsch, van Amersfoort, Gal — [BatchBALD (NeurIPS 2019, arXiv:1906.08158)](https://arxiv.org/abs/1906.08158). Diversity-aware batch.
- Sener, Savarese — [Active Learning via Core-Set (ICLR 2018, arXiv:1708.00489)](https://arxiv.org/abs/1708.00489). k-center-greedy; CORESET.
- Ash, Zhang, Krishnamurthy, Langford, Agarwal — [BADGE (ICLR 2020, arXiv:1906.03671)](https://arxiv.org/abs/1906.03671). Gradient-embedding k-means++.
- Yoo, Kweon — [Learning Loss for Active Learning (CVPR 2019, arXiv:1905.03677)](https://arxiv.org/abs/1905.03677). Task-agnostic loss-prediction AL.
- Sinha, Ebrahimi, Darrell — [Variational Adversarial Active Learning (ICCV 2019, arXiv:1904.00370)](https://arxiv.org/abs/1904.00370). VAE-based diversity.
- Beluch, Genewein, Nürnberger, Köhler — [The Power of Ensembles for Active Learning in Image Classification (CVPR 2018)](https://openaccess.thecvf.com/content_cvpr_2018/papers/Beluch_The_Power_of_CVPR_2018_paper.pdf). Ensembles vs MC-dropout for AL.

### Hard-negative mining + uncertainty

- Shrivastava, Gupta, Girshick — [OHEM / Online Hard Example Mining (CVPR 2016, arXiv:1604.03540)](https://arxiv.org/abs/1604.03540). Hard-negative mining baseline.
- Lin, Goyal, Girshick, He, Dollár — [Focal Loss / RetinaNet (ICCV 2017, arXiv:1708.02002)](https://arxiv.org/abs/1708.02002). Why training-time HNM has faded.
- Dalal, Triggs — [HOG / Histograms of Oriented Gradients (CVPR 2005)](https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf). Hard-negative mining, ancestor.
- Girshick — [R-CNN (CVPR 2014, arXiv:1311.2524)](https://arxiv.org/abs/1311.2524). The CNN-era bootstrapped HNM.

### Calibration

- Guo, Pleiss, Sun, Weinberger — [On Calibration of Modern Neural Networks (ICML 2017, arXiv:1706.04599)](https://arxiv.org/abs/1706.04599). ECE + temperature scaling.
- Küppers, Kronenberger, Shantia, Haselhoff — [Multivariate Confidence Calibration for Object Detection (CVPRW 2020, arXiv:2004.13278)](https://arxiv.org/abs/2004.13278). Detection-specific calibration.
- Liu, Lin, Han, Sun, Snoek — [SNGP (NeurIPS 2020, arXiv:2006.10108)](https://arxiv.org/abs/2006.10108). Distance-aware uncertainty.
- Teye, Azizpour, Smith — [MC-Batchnorm (ICML 2018, arXiv:1802.06455)](https://arxiv.org/abs/1802.06455). BatchNorm-as-Bayesian-approx.
- Lakshminarayanan, Pritzel, Blundell — [Deep Ensembles (NeurIPS 2017, arXiv:1612.01474)](https://arxiv.org/abs/1612.01474). Ensemble-based uncertainty.

### AL libraries + tooling

- [`baal` (Bayesian Active Learning Library)](https://github.com/baal-org/baal). Production-friendlier Bayesian AL.
- [`modAL`](https://github.com/modAL-python/modAL). scikit-learn-shaped AL.
- [FiftyOne Brain — Active Learning / hardness](https://docs.voxel51.com/user_guide/brain.html). CV-specific AL via FiftyOne.
- [`batchbald_redux`](https://github.com/BlackHC/batchbald_redux). Reference BatchBALD.
- [FAISS](https://github.com/facebookresearch/faiss). Nearest-neighbour backbone for CORESET at scale.

## Augmentation (chapter 04)

### Image-space augmentation

- Buslaev, Iglovikov, Khvedchenya, Parinov, Druzhinin, Kalinin — [Albumentations (Information 2020)](https://www.mdpi.com/2078-2489/11/2/125). The library paper.
- [Albumentations](https://albumentations.ai/) and [GitHub](https://github.com/albumentations-team/albumentations).
- [torchvision.transforms.v2](https://pytorch.org/vision/stable/transforms.html#v2-api). Modern torchvision pipelines.
- [`imgaug`](https://github.com/aleju/imgaug). Older but still used.
- [`kornia`](https://kornia.github.io/). GPU-side differentiable transforms.

### Compositional / policy-based augmentations

- Zhang, Cisse, Dauphin, Lopez-Paz — [Mixup (ICLR 2018, arXiv:1710.09412)](https://arxiv.org/abs/1710.09412).
- Yun, Han, Oh, Chun, Choe, Yoo — [CutMix (ICCV 2019, arXiv:1905.04899)](https://arxiv.org/abs/1905.04899).
- Bochkovskiy, Wang, Liao — [YOLOv4 / Mosaic (arXiv:2004.10934)](https://arxiv.org/abs/2004.10934).
- Cubuk, Zoph, Mane, Vasudevan, Le — [AutoAugment (CVPR 2019, arXiv:1805.09501)](https://arxiv.org/abs/1805.09501).
- Cubuk, Zoph, Shlens, Le — [RandAugment (NeurIPS 2020, arXiv:1909.13719)](https://arxiv.org/abs/1909.13719).
- Müller, Hutter — [TrivialAugment (ICCV 2021, arXiv:2103.10158)](https://arxiv.org/abs/2103.10158).
- DeVries, Taylor — [Cutout (arXiv:1708.04552)](https://arxiv.org/abs/1708.04552).
- Hendrycks, Mu, Cubuk, Zoph, Gilmer, Lakshminarayanan — [AugMix (ICLR 2020, arXiv:1912.02781)](https://arxiv.org/abs/1912.02781).

### Generative augmentation

- Trabucco, Doherty, Gurinas, Salakhutdinov — [Effective Data Augmentation with Diffusion Models (ICLR 2024, arXiv:2302.07944)](https://arxiv.org/abs/2302.07944).
- Azizi, Kornblith, Saharia, Norouzi, Fleet — [Synthetic Data from Diffusion Models Improves ImageNet Classification (TMLR 2023, arXiv:2304.08466)](https://arxiv.org/abs/2304.08466).
- He, Sun, Zheng, Chen, Yang — [Is Synthetic Data from Generative Models Ready for Image Recognition? (ICLR 2023, arXiv:2210.07574)](https://arxiv.org/abs/2210.07574).
- Burg, Sattler, Rubinstein, Matthew — [A Data Augmentation Perspective on Diffusion Models and Retrieval (NeurIPS 2023 WS, arXiv:2304.10253)](https://arxiv.org/abs/2304.10253).
- Zhang, Rao, Agrawala — [ControlNet (ICCV 2023, arXiv:2302.05543)](https://arxiv.org/abs/2302.05543). Grounded generative aug.
- [Hugging Face Diffusers](https://github.com/huggingface/diffusers) and the [inpainting pipeline docs](https://huggingface.co/docs/diffusers/main/en/using-diffusers/inpaint).
- Ruiz et al. — [DreamBooth (CVPR 2023, arXiv:2208.12242)](https://arxiv.org/abs/2208.12242). Per-subject fine-tuning for synthesis.

### GPU-side data loading

- [NVIDIA DALI](https://developer.nvidia.com/dali) and [docs](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/) and [GitHub](https://github.com/NVIDIA/DALI).
- [FFCV](https://github.com/libffcv/ffcv). Alternative high-throughput loader.
- [WebDataset](https://github.com/webdataset/webdataset). Streaming shard format.
- [`tf.data` service](https://www.tensorflow.org/api_docs/python/tf/data/experimental/service). TF-ecosystem equivalent.

## Synthetic data (chapter 05)

### Autonomous-systems simulators

- [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac-sim) and [docs](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html).
- [NVIDIA Omniverse](https://developer.nvidia.com/omniverse) and [Omniverse Replicator](https://docs.omniverse.nvidia.com/py/replicator/).
- [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) (and the older Isaac Gym it replaces).
- [Universal Scene Description (USD / Pixar)](https://openusd.org/). The industry-standard 3D scene format.
- [CARLA](https://carla.org/) and [docs](https://carla.readthedocs.io/en/latest/) and [ScenarioRunner](https://github.com/carla-simulator/scenario_runner).
- [NVIDIA DRIVE Sim](https://developer.nvidia.com/drive/simulation). Commercial AV-focused product.
- [Applied Intuition](https://www.appliedintuition.com/), [Cognata](https://cognata.com/), [Parallel Domain](https://paralleldomain.com/), [rFpro](https://rfpro.com/), [AVL AVSTAR](https://www.avl.com/), [dSPACE AURELION](https://www.dspace.com/en/pub/home/products/sw/experimentandvisualization/aurelion.cfm), [IPG CarMaker](https://ipg-automotive.com/en/). Commercial scenario-sim peers.
- [AirSim (Microsoft)](https://github.com/microsoft/AirSim). Archived; still used in research.
- [LGSVL Simulator](https://github.com/lgsvl/simulator). Archived.
- [AI2-THOR](https://ai2thor.allenai.org/), [Habitat 3.0](https://aihabitat.org/). Indoor embodied AI.
- [MuJoCo](https://mujoco.org/) + [MuJoCo-MJX](https://mujoco.readthedocs.io/en/stable/mjx.html). Physics-first sim.
- [Gazebo / Ignition](https://gazebosim.org/). The open-source robotics-sim lineage (OSRF / Open Robotics).
- [Blender](https://www.blender.org/) + [BlenderProc (DLR-RM)](https://github.com/DLR-RM/BlenderProc). Scriptable synthetic-data generation.
- [Waymax (Waymo)](https://github.com/waymo-research/waymax). Log-replay sim.
- [OpenAI Gym / Gymnasium](https://github.com/Farama-Foundation/Gymnasium). RL environment spec.

### Scenario-description standards

- [ASAM OpenSCENARIO 1.3 / 2.0](https://www.asam.net/standards/detail/openscenario/). Scenario-description standard.
- [ASAM OpenDRIVE](https://www.asam.net/standards/detail/opendrive/). Road-network description.
- [UNECE WP.29 Automated Lane Keeping Systems regulation](https://unece.org/transport/vehicle-regulations). Safety assurance regulatory reference.
- [SAE J3016](https://www.sae.org/standards/content/j3016_202104/). Levels-of-automation taxonomy.

### Sim-to-real research

- Tobin, Fong, Ray, Schneider, Zaremba, Abbeel — [Domain Randomization (IROS 2017, arXiv:1703.06907)](https://arxiv.org/abs/1703.06907).
- Peng, Andrychowicz, Zaremba, Abbeel — [Dynamics Randomization (ICRA 2018, arXiv:1710.06537)](https://arxiv.org/abs/1710.06537).
- Sadeghi, Levine — [CAD2RL (RSS 2017, arXiv:1611.04201)](https://arxiv.org/abs/1611.04201).
- Tremblay, Prakash, Acuna, Brophy, Jampani, Anil, To, Cameracci, Boochoon, Birchfield — [Training Deep Networks with Synthetic Data (CVPRW 2018, arXiv:1804.06516)](https://arxiv.org/abs/1804.06516).
- Prakash, Debnath, Behl, Jang, Bogomolov, Mahalanobis — [Structured Domain Randomization (ICRA 2019, arXiv:1810.10093)](https://arxiv.org/abs/1810.10093).
- OpenAI et al. — [Solving Rubik's Cube with a Robot Hand (arXiv:1910.07113)](https://arxiv.org/abs/1910.07113).
- Richter, Vineet, Roth, Koltun — [Playing for Data / GTA5 (ECCV 2016, arXiv:1608.02192)](https://arxiv.org/abs/1608.02192).
- Ros, Sellart, Materzynska, Vazquez, Lopez — [The SYNTHIA Dataset (CVPR 2016)](https://synthia-dataset.net/).
- Gulino, Fu, et al. — [Waymax (NeurIPS 2023, arXiv:2310.08710)](https://arxiv.org/abs/2310.08710).

### Diffusion-based synthetic data (long-tail)

- Sariyildiz, Alahari, Larlus, Kalantidis — [Fake it till you make it (CVPR 2023, arXiv:2212.08420)](https://arxiv.org/abs/2212.08420).
- Tian, Fan, Isola, Chang, Krishnan — [StableRep (NeurIPS 2023, arXiv:2306.00984)](https://arxiv.org/abs/2306.00984).
- Fan, Chen, et al. — [Scaling Laws of Synthetic Images for Model Training (CVPR 2024, arXiv:2312.04567)](https://arxiv.org/abs/2312.04567).
- Hu, Shen, Wallis, Allen-Zhu, Li, Wang, Wang, Chen — [LoRA (ICLR 2022, arXiv:2106.09685)](https://arxiv.org/abs/2106.09685).

### Public synthetic / simulation datasets

- [SYNTHIA](https://synthia-dataset.net/).
- [GTA5 for driving](https://arxiv.org/abs/1608.02192).
- [KITTI 360](https://www.cvlibs.net/datasets/kitti-360/). Real-+-synthetic hybrid.
- [Hypersim](https://github.com/apple/ml-hypersim). High-quality indoor synthetic.
- [SceneFlow](https://lmb.informatik.uni-freiburg.de/resources/datasets/SceneFlowDatasets.en.html). Flow / stereo synthetic.

## Dataset versioning + analysis + datasheets (chapter 06)

### Versioning tools

- [DVC](https://dvc.org/) and [docs](https://dvc.org/doc) and [GitHub](https://github.com/iterative/dvc).
- [Git LFS](https://git-lfs.com/). Not a dataset-version tool at scale — but useful to know.
- [Pachyderm](https://www.pachyderm.com/). Kubernetes-native data-versioning.
- [LakeFS](https://lakefs.io/). Object-store versioning.
- [Delta Lake](https://delta.io/), [Apache Iceberg](https://iceberg.apache.org/), [Apache Hudi](https://hudi.apache.org/). Table-format versioning (tabular).
- [Weights & Biases Artifacts](https://docs.wandb.ai/guides/artifacts).
- [MLflow](https://mlflow.org/) and [Comet](https://www.comet.com/). Experiment tracking + artifact storage adjacent.
- [ClearML Data](https://clear.ml/docs/latest/docs/clearml_data/).
- [Hugging Face Datasets + Hub](https://huggingface.co/docs/datasets/).
- [LanceDB](https://lancedb.com/) and [DeepLake (ActiveLoop)](https://www.deeplake.ai/).

### Analysis tools

- [Voxel51 FiftyOne](https://docs.voxel51.com/). The dataset-and-model analysis plane.
- [FiftyOne Brain](https://docs.voxel51.com/user_guide/brain.html). Embeddings, similarity, uniqueness, mistakenness, duplicates.
- [FiftyOne Zoo](https://docs.voxel51.com/user_guide/dataset_zoo/index.html) and [Model Zoo](https://docs.voxel51.com/user_guide/model_zoo/index.html).
- [`cleanlab`](https://github.com/cleanlab/cleanlab) and [CleanLab Studio](https://cleanlab.ai/).
- [Lightly](https://www.lightly.ai/) and [`lightly-ai/lightly`](https://github.com/lightly-ai/lightly).
- [Aquarium Learning (now Spot AI)](https://www.aquariumlearning.com/).
- [Encord Active](https://encord.com/active/).
- [Scale Nucleus](https://scale.com/nucleus).

### Datasheets / Model Cards / governance artefacts

- Gebru, Morgenstern, Vecchione, Vaughan, Wallach, Daumé III, Crawford — [Datasheets for Datasets (CACM 2021, arXiv:1803.09010)](https://arxiv.org/abs/1803.09010).
- Mitchell, Wu, Zaldivar, Barnes, Vasserman, Hutchinson, Spitzer, Raji, Gebru — [Model Cards (FAT* 2019, arXiv:1810.03993)](https://arxiv.org/abs/1810.03993).
- Bender, Friedman — [Data Statements for NLP (TACL 2018)](https://aclanthology.org/Q18-1041/).
- Holland, Hosny, Newman, Joseph, Chmielinski — [Dataset Nutrition Labels (arXiv:1805.03677)](https://arxiv.org/abs/1805.03677) and [datanutrition.org](https://datanutrition.org/).
- [MLCommons Croissant](https://github.com/mlcommons/croissant). Machine-readable datasheet JSON-LD.
- [Hugging Face Dataset Cards](https://huggingface.co/docs/hub/datasets-cards). Practical implementation.
- Martin, Waldman — [Datasheets for ML Teams (arXiv:2303.17128)](https://arxiv.org/abs/2303.17128). Team-adoption framing.
- Northcutt, Jiang, Chuang — [Confident Learning (JAIR 2021, arXiv:1911.00068)](https://arxiv.org/abs/1911.00068). Label-error detection.

## Handoff / ML-platform / MLOps (chapter 07)

- Sculley, Holt, Golovin, Davydov, Phillips, Ebner, Chaudhary, Young, Crespo, Dennison — [Hidden Technical Debt in Machine Learning Systems (NeurIPS 2015)](https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html).
- Breck, Cai, Nielsen, Salib, Sculley — [The ML Test Score (BigData 2017)](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/).
- Paleyes, Urma, Lawrence — [Challenges in Deploying Machine Learning (ACM Comput. Surv. 2022, arXiv:2011.09926)](https://arxiv.org/abs/2011.09926).
- Pineau, Vincent-Lamarre, Sinha, Larivière, Beygelzimer, d'Alché-Buc, Fox, Larochelle — [The ML Reproducibility Checklist (NeurIPS)](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf).
- [MLOps: Continuous Delivery and Automation Pipelines in ML (Google Cloud)](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning).

### Pipeline / infra tooling (the peer builds; CV engineering authors the contract against)

- [Apache Airflow](https://airflow.apache.org/), [Prefect](https://www.prefect.io/), [Dagster](https://dagster.io/).
- [Kubeflow Pipelines](https://www.kubeflow.org/docs/components/pipelines/), [Argo Workflows](https://argoproj.github.io/argo-workflows/), [Metaflow](https://metaflow.org/).
- [Ray](https://www.ray.io/) and [Ray Data](https://docs.ray.io/en/latest/data/data.html).
- [Apache Spark](https://spark.apache.org/), [Apache Flink](https://flink.apache.org/), [Apache Beam](https://beam.apache.org/).
- [Feast](https://feast.dev/), [Tecton](https://www.tecton.ai/). Feature-store references.

### Model registry / rollout / monitoring surface (the MLOps peer owns)

- [MLflow Model Registry](https://mlflow.org/docs/latest/model-registry.html).
- [Weights & Biases Models](https://docs.wandb.ai/guides/models/).
- [KServe](https://kserve.github.io/website/), [Seldon Core](https://www.seldon.io/).
- [BentoML](https://bentoml.com/), [Ray Serve](https://docs.ray.io/en/latest/serve/index.html), [NVIDIA Triton](https://developer.nvidia.com/triton-inference-server).
- [Arize](https://arize.com/), [Fiddler](https://www.fiddler.ai/), [WhyLabs](https://whylabs.ai/), [Evidently AI](https://www.evidentlyai.com/). Drift-monitoring / observability.

## Peer-track and internal cross-references

- [mod-103 — detection, segmentation, tracking](../mod-103-detection-segmentation-tracking-production/). The model families this module trains and evaluates.
- [mod-106 — generative vision and diffusion](../mod-106-generative-vision-and-diffusion/). The diffusion backbone used by chapter 04 and chapter 05.
- [mod-108 — CV evaluation, robustness, safety](../mod-108-cv-evaluation-robustness-and-safety/). The downstream consumer of slice definitions and Datasheets.
- [mod-109 — CV model compression and edge deployment](../mod-109-cv-model-compression-and-edge-deployment/). Consumer of calibration slices.
- [mod-110 — perception for autonomous systems](../mod-110-perception-for-autonomous-systems/). Vertical-depth consumer of chapter 05.
- `ai-infra-ml-platform` (peer, level 30). Builds the pipelines CV engineering specs.
- `ai-infra-mlops` (peer, level 25). Builds the registry / rollout / monitoring surface.
- `fine-tuning-engineer` (peer, level 30). Owns deep DreamBooth / LoRA / consistency-distillation recipes used in chapter 05.
- `ai-eval-engineer` (peer, level 30). The downstream consumer of slice definitions + eval contracts from chapter 07.
