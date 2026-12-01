<p align="center">
  <img src="assets/mit-critical-data-logo.png" alt="MIT Critical Data" width="120">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2604.24597"><img src="https://img.shields.io/badge/arXiv-2604.24597-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/datasets/MITCriticalData/qml-mimic-cxr-embeddings"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-dataset-yellow.svg" alt="Hugging Face dataset"></a>
  <a href="https://sebasmos.github.io/qml-medimage/"><img src="https://img.shields.io/badge/project-page-A31F34.svg" alt="Project page"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-blue.svg" alt="MIT licence"></a>
</p>

# Validating Quantum Kernels on Medical Foundation Model Embeddings

**A map of where a quantum kernel SVM leads, matches or trails classical models on chest radiograph embeddings.**

Read the paper on [arXiv](https://arxiv.org/abs/2604.24597) or the [project page](https://sebasmos.github.io/qml-medimage/).

<p align="center">
  <img src="assets/fig_overview.png" alt="Four panels: no difference from class-weighted SVMs and a lead for the best tuned classical model on the insurance label; equivalence with a tuned RBF SVM within 0.5 AUC points with the most training rows; the two-repetition map leads on engineered labels; the bandwidth rule removes kernel concentration." width="760">
</p>

## What we found

We compare quantum kernel SVMs (QSVMs) with classical models in simulation, under one matched protocol, on
MIMIC-CXR embeddings from three encoders (MedSigLIP, RAD-DINO, ViT-B/32), six finding labels, CheXpert,
MIMIC-IV-ECHO, ten OpenML datasets, MNIST and Fashion-MNIST. Whether the QSVM wins depends on its configuration
and the label.

**It leads where the label follows its kernel.** On non-clinical labels engineered from its own kernel geometry, a
two-repetition feature map beats the best tuned classical model by 2.1 (MedSigLIP) and 1.2 (RAD-DINO) percentage
points of accuracy after comparator controls; the one-repetition map shows no lead. On real labels, two settings
with 100 and 200 training rows led comparators on reduced features by 4.4 and 2.2 F1 points and replicated on new
patients of the same cohort.

**It matches class-weighted SVMs on the same features.** We detect no difference from class-weighted linear and RBF
SVMs, with every interval within 1.2 F1 points; a tuned RBF SVM stays 0.3 to 0.6 points ahead, and with the most
training rows the two kernels are equivalent within a pre-specified margin of 0.5 AUC points.

**It trails tuned models that read the full embedding**, by 3.7 to 4.1 F1 points. Given the full embedding it
reaches their AUC, so the compression to a few principal components accounts for most of the gap.

**Its kernel concentrates between 48 and 96 qubits**, unless a bandwidth that shrinks with the qubit count makes it
nearly Gaussian. With 4,096 shots per kernel entry, and under simulated noise at up to 8 qubits, the mean F1 stays
within 2 points of the exact kernel.

**Pipeline choices can fake an advantage.** Normalising only the training kernel, or comparing with an unweighted
linear SVM, creates an apparent quantum advantage. Before claiming one, match kernel scaling, class weights and
tuning, and test ties for equivalence.

## Reproduce

Every table and figure of the paper is regenerated from the stored results in seconds, and compared with the
paper: see [`reproducibility/README.md`](reproducibility/README.md), which also maps each paper item to its
experiment folders, Slurm scripts and compute.

```bash
conda create -n qml-medimage python=3.11 -y && conda activate qml-medimage
pip install -r requirements.txt && pip install -e .
python -m pytest tests -q                    # CPU; GPU-only tests skip without a GPU
bash reproducibility/reproduce_paper.sh      # 46 tables and 8 figures, checked against the paper
```

| Path | Content |
|---|---|
| `qml_exact/` | data loading and splits, exact quantum kernels, kernel geometry, SVM fitting, statistics |
| `qve/`, `scripts/`, `slurm/` | GPU kernels (cuTensorNet), preprocessing, launchers |
| `results/2026-11_*/` | one folder per experiment: code, Slurm scripts, aggregate results as obtained, `checksums.md5` |
| `reproducibility/` | paper-only reproduction: environment, data, runs, tables and figures |
| `tests/` | test suite (`test_*.py`) and stored outputs of exploratory runs |

## Data

No image, embedding, label or patient identifier is in this repository, only aggregate results. The embeddings,
labels and subset lists are in the gated Hugging Face dataset
[`MITCriticalData/qml-mimic-cxr-embeddings`](https://huggingface.co/datasets/MITCriticalData/qml-mimic-cxr-embeddings).
Access requires credentialed PhysioNet access to MIMIC-CXR and MIMIC-IV (including the CITI data or specimens
training) under the PhysioNet data use agreement; clinical columns are rebuilt from your own PhysioNet copy with the
dataset's `restore_columns.py`. The CheXpert experiments need the Stanford AIMI CheXpert research use agreement and
your own copy of CheXpert. The source images and records are not redistributed. Set `QML_EMBEDDINGS_DIR` to your
copy of the dataset.

## Licence

[MIT](LICENSE), for the code and the aggregate results.

## Citation

```bibtex
@misc{cajasordonez2026validating,
  title         = {Validating Quantum Kernels on Medical Foundation Model Embeddings},
  author        = {Cajas Ord{\'o}{\~n}ez, Sebasti{\'a}n and Ocampo Osorio, Felipe and Koh, Dax Enshan and
                   Al Attrach, Rafi and Marzullo, Aldo and Guerra-Adames, Ariel and Andrade, J. Alejandro and
                   Goh, Siong Thye and Chen, Chi-Yu and Gorijavolu, Rahul and Yang, Xue and
                   Hebdon, Noah Dane and Celi, Leo Anthony},
  year          = {2026},
  eprint        = {2604.24597},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2604.24597}
}
```
