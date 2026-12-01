# Reproducing the paper

This folder regenerates every table and figure of *Validating Quantum Kernels on Medical Foundation Model
Embeddings* from the results stored in `results/`, and documents how each result was computed. Run every
command from the repository root.

## (a) Environment

```bash
bash reproducibility/setup_env.sh      # conda env qml-medimage: Python 3.11, pinned requirements, pip install -e ., tests
conda activate qml-medimage
```

Step (d) needs only Python 3 with numpy, pandas and matplotlib. Step (c) needs the full environment; the GPU
kernels (`cuquantum`) need CUDA 12, and every result can also be computed on CPU with `qml_exact/`.

## (b) Embeddings (needed only for step c)

The frozen embeddings, labels and subset lists are in the gated Hugging Face dataset
[`MITCriticalData/qml-mimic-cxr-embeddings`](https://huggingface.co/datasets/MITCriticalData/qml-mimic-cxr-embeddings),
open to credentialed PhysioNet users (see the main README for the terms).

```bash
export HF_TOKEN=...                                  # a token with access to the gated dataset
export QML_EMBEDDINGS_DIR=/path/to/qml-mimic-cxr-embeddings
bash reproducibility/get_embeddings.sh               # downloads into $QML_EMBEDDINGS_DIR
```

Then rebuild the clinical columns from your own PhysioNet copy of MIMIC-CXR and MIMIC-IV with the dataset's
`restore_columns.py`, as its README describes. `qml_exact/data.py` reads `QML_EMBEDDINGS_DIR`.

## (c) Experiment runs

[`experiments.csv`](experiments.csv) lists the 48 result folders behind the paper: the paper items each one
feeds, its Slurm scripts in launch order (smoke test first, then the array, then the aggregation), its aggregator
and an upper bound on its compute (the time limits of the scripts times their CPUs, GPUs and array tasks). Launch
from the repository root, for example:

```bash
sbatch results/2026-11_scale_v3/run_scale.sbatch     # the array
sbatch results/2026-11_scale_v3/agg.sbatch           # the aggregation, once the array has finished
```

The scripts carry the partitions and resource requests of the MIT ORCD cluster (`mit_normal`,
`mit_preemptable`); adapt the `#SBATCH` lines to your system. The upper bounds add up to about
62,522 CPU-hours and 14 GPU-hours; actual use was lower. No quantum hardware is needed. Per-row
predictions and per-task files stay on the cluster under the PhysioNet terms; the folders keep the aggregates
the paper reads.

## (d) Tables and figures from the stored results

```bash
bash reproducibility/reproduce_paper.sh              # seconds; writes reproducibility/build/
bash reproducibility/reproduce_paper.sh --from-raw   # also re-derives the 37 harmonised aggregate files first
python reproducibility/verify_results.py             # every results/**/checksums.md5
```

`collect_paper_data.py` copies the 360 aggregate files listed in
[`paper_manifest.csv`](paper_manifest.csv) into `build/data/`, checking each md5; `generators/build_tables.py` and
`generators/make_figures.py` write `build/tables/` and `build/figures/`; `compare_with_paper.py` compares them
with the tables and figures of the paper in `expected/`. Expected output: 46 of 46 tables equal to the
paper and 8 of 8 figures pixel-identical.

### Headline numbers

| Headline number (abstract) | Paper item | Output | Folders |
|---|---|---|---|
| QSVM within 1.2 F1 points of class-weighted linear and RBF SVMs; tuned RBF SVM 0.3 to 0.6 points ahead; best tuned classical models on the full embedding 3.7 to 4.1 points ahead | Table 1 | `build/tables/tab_main_bands.tex` | `bands_holm`, `bands_tuned_quantum`, `bands_auc`, `bands_holdout` |
| Two-repetition map leads the best tuned classical model on engineered labels by 2.1 (MedSigLIP) and 1.2 (RAD-DINO) accuracy points after comparator controls | Figure 3, Table S18 | `build/figures/fig_favourable.pdf`, `build/tables/tab_lead_stages.tex` | `favourable_regime*` |
| Leads of 4.4 and 2.2 F1 points at 100 and 200 training rows that replicate on new patients | Table S21 | `results/2026-11_candidate_leads_new_data/qrp_cells.csv` | `candidate_leads_new_data` |
| Equivalence within 0.5 AUC points with the most training rows | Figure 1b, Table S40 | `build/tables/tab_s5_scale.tex` | `method_larger_n` |
| Kernel concentration between 48 and 96 qubits unless the bandwidth shrinks with qubit count | Figure 4, Figure S4, Table S39 | `build/figures/fig_scale_gap.pdf`, `build/tables/tab_scale_v3.tex` | `scale_v3` |
| 4,096 shots and simulated noise up to 8 qubits keep mean F1 within 2 points of the exact kernel | Figure 5, Tables S46 and S47 | `build/tables/tab_finite_shot.tex`, `build/tables/tab_noise_v3.tex` | `finite_shot_train_only`, `noise_v3*` |

### Every table and figure

Folders are under `results/2026-11_*`; `experiments.csv` gives their run commands and compute. Tables and figures
whose folders include harmonised files are built through `results/2026-11_minmax_audit/build_paper_data_to.py`.

| Paper item | Command (in `reproducibility/`) | Output (in `reproducibility/`) | Folders |
|---|---|---|---|
| Table 1 | `reproduce_paper.sh` | `build/tables/tab_main_bands.tex` | `bands_auc`, `bands_holdout`, `bands_holm`, `bands_tuned_quantum`, +1 more |
| Table 2 | `reproduce_paper.sh` | `build/tables/tab_findings_main.tex` | `method_chexpert_labels_train_only` |
| Table 3 | `reproduce_paper.sh` | `build/tables/tab_echo_main.tex` | `round8_followups` |
| Figure 1 | `reproduce_paper.sh --only overview` | `build/figures/fig_overview.pdf` | `bands_auc`, `bands_holdout`, `bands_holm`, `bands_tuned_quantum_widegrid`, +11 more |
| Figure 2 | `reproduce_paper.sh --only bands` | `build/figures/fig_bands.pdf` | `bands_auc`, `bands_holdout`, `bands_holm`, `bands_tuned_quantum_widegrid`, +1 more |
| Figure 3 | `reproduce_paper.sh --only favourable` | `build/figures/fig_favourable.pdf` | `bands_two_repetition_edges`, `favourable_regime`, `favourable_regime_b1_train_only`, `favourable_regime_comparators`, +6 more |
| Figure 4 | `reproduce_paper.sh --only scale_gap` | `build/figures/fig_scale_gap.pdf` | `scale_v3` |
| Figure 5 | `reproduce_paper.sh --only finite_shot` | `build/figures/fig_finite_shot.pdf` | `finite_shot_train_only` |
| Supplementary Figure S3 | `reproduce_paper.sh --only favourable_seedsets` | `build/figures/fig_favourable_seedsets.pdf` | `favourable_regime`, `favourable_regime_b1_train_only`, `favourable_regime_comparators`, `favourable_regime_comparators_mlp`, +5 more |
| Supplementary Figure S4 | `reproduce_paper.sh --only concentration` | `build/figures/fig_concentration.pdf` | `scale_v3` |
| Supplementary Figure S5 | `reproduce_paper.sh --only learning_curves` | `build/figures/fig_learning_curves.pdf` | `method_larger_n` |
| Supplementary Table S1 | `reproduce_paper.sh` | `build/tables/tab_datasets_full.tex` | `extract_train_only`, `method_chexpert_insurance_train_only`, `method_chexpert_labels_train_only`, `method_encoding_range_train_only`, +7 more |
| Supplementary Table S2 | `reproduce_paper.sh` | `build/tables/tab_datasets.tex` | `extract_train_only`, `method_chexpert_insurance_train_only`, `method_chexpert_labels_train_only`, `method_encoding_range_train_only`, +7 more |
| Supplementary Table S3 | `reproduce_paper.sh` | `build/tables/tab_smallangle.tex` | `proposition_check` |
| Supplementary Table S4 | `reproduce_paper.sh` | `build/tables/tab_crosscheck.tex` | `scale_gpu` |
| Supplementary Table S5 | `reproduce_paper.sh` | `build/tables/tab_multigpu.tex` | `method_mpi_scaling`, `multigpu_h200_same_node`, `multigpu_l40s_same_node` |
| Supplementary Table S8 | `reproduce_paper.sh` | `build/tables/tab_pitfall_scaling.tex` | `rerun_v2` |
| Supplementary Table S9 | `reproduce_paper.sh` | `build/tables/tab_bands_holm.tex` | `bands_auc`, `bands_holdout`, `bands_holm`, `bands_tuned_quantum_widegrid` |
| Supplementary Table S11 | `reproduce_paper.sh` | `build/tables/tab_equivalence_x4.tex` | `method_equivalence`, `method_equivalence_x4_train_only` |
| Supplementary Table S12 | `reproduce_paper.sh` | `build/tables/tab_main_bands_auc.tex` | `bands_auc`, `bands_holdout`, `bands_holm`, `bands_tuned_quantum`, +1 more |
| Supplementary Table S13 | `reproduce_paper.sh` | `build/tables/tab_bands_tuned.tex` | `bands_tuned_quantum` |
| Supplementary Table S14 | `reproduce_paper.sh` | `build/tables/tab_bands_tuned_auc.tex` | `bands_tuned_quantum` |
| Supplementary Table S15 | `reproduce_paper.sh` | `build/tables/tab_favourable_regime.tex` | `favourable_regime`, `favourable_regime_b1_train_only`, `favourable_regime_comparators`, `favourable_regime_comparators_mlp`, +5 more |
| Supplementary Table S16 | `reproduce_paper.sh` | `build/tables/tab_quantum_leads.tex` | `favourable_regime` |
| Supplementary Table S17 | `reproduce_paper.sh` | `build/tables/tab_widegrid.tex` | `favourable_regime`, `favourable_regime_b1_train_only`, `favourable_regime_comparators`, `favourable_regime_comparators_mlp`, +5 more |
| Supplementary Table S18 | `reproduce_paper.sh` | `build/tables/tab_lead_stages.tex` | `favourable_regime`, `favourable_regime_b1_train_only`, `favourable_regime_comparators`, `favourable_regime_comparators_mlp`, +5 more |
| Supplementary Table S21 | stored table (see Folders) | `results/2026-11_candidate_leads_new_data/qrp_cells.csv` | `candidate_leads_new_data` |
| Supplementary Table S23 | `reproduce_paper.sh` | `build/tables/tab_methods.tex` | `method_geometry_guided_train_only`, `method_reopen_dead_ends_train_only`, `method_stacking_diversity_train_only`, `method_subgroup_behaviour_train_only`, +1 more |
| Supplementary Table S24 | `reproduce_paper.sh` | `build/tables/tab_encoders.tex` | `extract_train_only` |
| Supplementary Table S25 | `reproduce_paper.sh` | `build/tables/tab_labels_v2.tex` | `tier3_labels_v2_train_only` |
| Supplementary Table S26 | `reproduce_paper.sh` | `build/tables/tab_findings.tex` | `method_chexpert_labels_train_only` |
| Supplementary Table S27 | `reproduce_paper.sh` | `build/tables/tab_chexpert_means.tex` | `method_chexpert_insurance_train_only` |
| Supplementary Table S28 | `reproduce_paper.sh` | `build/tables/tab_uci.tex` | `method_uci_datasets` |
| Supplementary Table S29 | `reproduce_paper.sh` | `build/tables/tab_mnist.tex` | `method_mnist_fmnist` |
| Supplementary Table S30 | `reproduce_paper.sh` | `build/tables/tab_encoding.tex` | `method_encoding_range_train_only` |
| Supplementary Table S31 | `reproduce_paper.sh` | `build/tables/tab_non_medical.tex` | `public_b01_train_only` |
| Supplementary Table S32 | `reproduce_paper.sh` | `build/tables/tab_nvidia_mnist_a.tex` | `method_mnist_fmnist` |
| Supplementary Table S33 | `reproduce_paper.sh` | `build/tables/tab_geometry.tex` | `kernel_geometry_effrank_train_only` |
| Supplementary Table S34 | `reproduce_paper.sh` | `build/tables/tab_f1_age_link.tex` | `round8_followups` |
| Supplementary Table S35 | `reproduce_paper.sh` | `build/tables/tab_chexpert.tex` | `method_chexpert_insurance_train_only` |
| Supplementary Table S36 | `reproduce_paper.sh` | `build/tables/tab_larger_n.tex` | `method_larger_n` |
| Supplementary Table S37 | `reproduce_paper.sh` | `build/tables/tab_nvidia_mnist_b.tex` | `method_mnist_fmnist` |
| Supplementary Table S38 | `reproduce_paper.sh` | `build/tables/tab_trained_circuit_2.tex` |  |
| Supplementary Table S39 | `reproduce_paper.sh` | `build/tables/tab_scale_v3.tex` | `scale_v3` |
| Supplementary Table S40 | `reproduce_paper.sh` | `build/tables/tab_s5_scale.tex` | `method_larger_n` |
| Supplementary Table S41 | `reproduce_paper.sh` | `build/tables/tab_s7_followups.tex` | `method_larger_n` |
| Supplementary Table S42 | `reproduce_paper.sh` | `build/tables/tab_s9_gaps.tex` | `method_larger_n` |
| Supplementary Table S43 | `reproduce_paper.sh` | `build/tables/tab_s9_fairness.tex` | `method_larger_n`, `round8_followups` |
| Supplementary Table S44 | `reproduce_paper.sh` | `build/tables/tab_s9_rerun.tex` | `method_larger_n` |
| Supplementary Table S45 | `reproduce_paper.sh` | `build/tables/tab_f4_echo.tex` | `round8_followups` |
| Supplementary Table S46 | `reproduce_paper.sh` | `build/tables/tab_noise_v3.tex` | `noise_v3`, `noise_v3_all_rows_train_only`, `noise_v3_train_only` |
| Supplementary Table S47 | `reproduce_paper.sh` | `build/tables/tab_finite_shot.tex` | `finite_shot_train_only` |
| Supplementary Table S48 | `reproduce_paper.sh` | `build/tables/tab_finite_shot_identity.tex` | `finite_shot_train_only` |
| Supplementary Table S49 | `reproduce_paper.sh` | `build/tables/tab_s8_interpretability.tex` | `method_interpretability` |
| Supplementary Table S50 | `reproduce_paper.sh` | `build/tables/tab_pitfall_embeddings.tex` | `audit` |
