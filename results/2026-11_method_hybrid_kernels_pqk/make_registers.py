"""Writes blindspots.csv and tested.csv (single source for the branch README and the board package). Statuses of items that depend on the controls of 3 Nov are filled from STATUS (edited when the results are in)."""
import csv
import sys

out_dir = sys.argv[1]
STATUS = {                      # filled in after the controls have run
    'N1': 'Running',
    'P1': 'Running',
    'E2': 'Running',
    'L1': 'Running',
    'GPU': 'Running',
    'F1': 'Running',
    'XGB1': 'Running',
    'XGB1T': 'Running',
}
if len(sys.argv) > 2:
    import json
    STATUS.update(json.load(open(sys.argv[2])))

B = [
    # id, area, blind_spot, detail, status, why_it_matters, next_step, priority
    ('B01', 'Data', 'One data family in the #60 tests',
     'The matched-bandwidth, tuned, planted-signal, small-n, learned-weight and entangling-circuit tests ran on MIMIC chest X-ray embeddings of two encoders, mostly the insurance label. The public-data replication reproduced the proposal\'s pipeline, not these controls; the other public sets (ten UCI sets, MNIST, a second chest set) were tested for other methods.',
     'Not tested', 'Conclusions may not transfer to molecules, other modalities or other labels.', 'Run the matched-bandwidth, tuned and planted-signal comparisons on the public DYRK1A data and on one non-medical public set.', 'High'),
    ('B02', 'Data', 'Other labels only at 4 to 12 qubits', 'Six other chest-finding labels were run at 4 to 12 qubits; the hybrid lead appeared on them for one encoder.',
     'Not tested', 'Whether the lead persists in the concentrated regime (64 to 256 qubits) is unknown.', 'Extend the other-label experiment to 64, 128 and 256 qubits (about 720 runs).', 'Medium'),
    ('B03', 'Data', 'No external validation or distribution shift', 'Every seed is a random draw from one cohort; there is no other site, period or population.',
     'Not tested', 'Gaps of 0.002 to 0.005 AUC are smaller than typical shifts between cohorts.', 'A temporal or site split, if the cohort allows one.', 'Medium'),
    ('B04', 'Data', 'Provenance of the embedding files', 'The exact model ids of the 25 February embeddings are unconfirmed; one stored seed-0 vector is wrong and left untouched; re-extracted and legacy folders coexist.',
     'Open (external)', 'The encoders are described as reconstructed, not as identified.', 'Wait for the authors\' ids; MedSigLIP v2 was re-extracted and is the one used.', 'Medium'),
    ('B05', 'Data', 'Training size', 'Hybrid sets and projected kernels were tested at about 1,900 rows and at 100 to 600 rows only.',
     'Partly tested', 'Kernel advantages may grow or shrink with the number of labelled rows.', 'Repeat the hybrid-set and projected-kernel comparison at larger N (done for other methods in a separate experiment).', 'Low'),
    ('B06', 'Methods', 'Circuits are classically simulable', 'The product-state circuit has bond dimension 2 and the entangling circuits at most 8, so every kernel is computed exactly on a classical computer; no hardware, shot noise or noise model.',
     'By design', 'The study tests feature maps, not quantum resources.', 'Out of scope.', 'n/a'),
    ('B07', 'Methods', 'Few circuit families', 'Product-state, ZZ-type (diagonal between Hadamard layers, IQP-like), hardware-efficient circuits and, since follow-up F1, a Hamiltonian-evolution (transverse-field Ising, data-dependent couplings) circuit; no data re-uploading with trainable layers, no two-dimensional connectivity, no all-to-all gates (not matrix-product-state friendly).',
     '@F1', 'Another family could behave differently.', 'Add a family to the entangling driver (done for the Ising evolution, F1).', 'Medium'),
    ('B08', 'Methods', 'Projected-kernel observables', 'One-qubit Pauli expectations and nearest-neighbour two-qubit correlators only.',
     'Partly tested', 'Richer or learned observables might help.', 'Three-local or randomized-Pauli (classical-shadow) features.', 'Low'),
    ('B09', 'Methods', 'One learner, partial tuning', 'A class-balanced SVC with C = 1 (C tuned for a subset, effect small). XGBoost was added in follow-up XGB1 (two passes over small grids); there is no kernel ridge, Gaussian process or neural network on kernel features.',
     '@XGB1', 'The classical bar might be higher, or the kernel lead different, with other learners.', 'Kernel ridge and a neural network; a larger XGBoost search.', 'Medium'),
    ('B10', 'Methods', 'Learned multiple-kernel learning', 'Only alignment weights and simplex-grid weights were run; fully learned weights (#55), supervised projection (#56) and per-feature bandwidth (#57) are assigned to a collaborator.',
     'Not tested (assigned)', 'The hybrid idea may need learned weights beyond these two rules.', 'Issues #55 to #57.', 'Medium'),
    ('B11', 'Methods', 'The eight quantum maps of the cited work are an assumption', 'The cited text lists no circuits; the replication used eight angle-embedding variants on public data.',
     'Open (external)', 'The replication tests our reconstruction, not their model.', 'Obtain their code or circuit list.', 'Medium'),
    ('B12', 'Methods', 'Only q PCA components as kernel input', 'Kernels see q components while a linear model on the full embedding is ahead by 0.006 to 0.046 AUC.',
     'Not tested', 'Kernels on richer inputs could change the ordering.', 'Kernels on supervised-projected features (#56).', 'Medium'),
    ('B13', 'Statistics', 'The 20 splits are not independent', 'The 20 seed files share 6.4 percent of their patients on average (5.0 to 7.6 percent); no patient occurs twice inside one file; the sign-flip tests treat seeds as exchangeable.',
     'Tested (quantified)', 'patient_overlap.py, patient_overlap.txt.', 'A patient-clustered bootstrap (not done).', 'Low'),
    ('B14', 'Statistics', 'Forking paths', 'The matched-set contrasts of C2 and C3 were added after earlier results and are labelled exploratory; the replication of the small-n signal shares its test rows; fresh seeds do not exist (the embedding splits cover seeds 0 to 19).',
     'Documented', 'Only follow-up A, C2c, X1, H1, H2, E1, E2, N1, P1, L1, F1 and XGB1 had their rule fixed before the run.', 'New splits from the data provider and a replication with fresh seeds.', 'Medium'),
    ('B15', 'Statistics', 'No negative control until now', 'No run had shown that the pipeline returns AUC 0.5 and calibrated p-values when the labels carry no signal.',
     '@N1', 'Control N1: labels permuted, 240 runs.', 'See control N1 in the README.', 'High'),
    ('B16', 'Statistics', 'No power calculation', 'The planted-signal control (4 to 12 qubits) is capped by the AUC ceiling of the tuned RBF (0.995) and is not a power calculation; the real-data intervals have half-widths of 0.0008 to 0.0027.',
     '@P1', 'Control P1 repeats it at 64 to 256 qubits.', 'See control P1; a formal equivalence test with a stated margin.', 'Medium'),
    ('B17', 'Statistics', 'Equivalence margins', '"Within 0.004 AUC" statements rest on 90 percent bootstrap intervals, not on pre-registered equivalence tests.',
     'Documented', 'A reader may take them as equivalence at a clinically relevant margin.', 'Equivalence tests with a stated margin.', 'Low'),
    ('B18', 'Statistics', 'Metrics', 'AUC is primary, F1 at two thresholds secondary; no calibration, decision-curve or subgroup analysis.',
     'Not tested', 'A kernel could differ in calibration or in subgroups.', 'Brier score and subgroup AUC by sex and age.', 'Low'),
    ('B19', 'Process', 'Review depth', 'The final audit was one AI-agent pass plus recomputation by the analyst; no human statistician reviewed code or write-up; the controls added after the audit were checked by recomputation only.',
     'Open', 'An error shared by the analyst and the agent would pass.', 'A second independent reviewer, human if possible.', 'High'),
    ('B20', 'Numerics', 'Near-ties in cross-validated selection', '12 of 6,800 (H1), 5 of 6,800 (H2) and 4 of 240 (E1) recomputed values differ because candidates with almost equal cross-validated AUC are resolved differently with another thread count; the largest effect is 0.017 on one run.',
     'Documented', 'Results reproduce to about 0.001 on the affected cells.', 'A deterministic tie-break and a rerun.', 'Low'),
    ('B21', 'Numerics', 'GPU path at 256 qubits', 'GPU against CPU kernels were compared on synthetic angles at 16, 64, 128 and 256 qubits for the three circuits of C4 and for the Ising circuit of F1, at three angle scales each: largest absolute difference 6e-13, largest relative difference 2.5e-12 (entries above 1e-3), Bloch vectors 1.5e-12; Blackwell GPUs fail and are excluded by node name.',
     'Tested (3 Nov)', 'test_gpu_vs_cpu.py, test_mps_general.py gpu, test_mps_fam.py gpu, the repository suite on a GPU node.', 'Done (3 Nov).', 'Low'),
    ('B22', 'Numerics', 'Transductive MinMax step', 'The final MinMax scaling of the angles is fitted on training and test features together (no labels), the same for all methods; its effect had never been measured.',
     '@L1', 'Control L1: MinMax fitted on the training rows only.', 'See control L1 in the README.', 'Medium'),
    ('B23', 'Numerics', 'Float64 floor at many qubits', 'Raw fidelities reach 1e-33 at 256 qubits, below float64 resolution next to an overlap of 1; the exponential footing of a near-identity Gram is numerically fragile (one value differs by 0.005 between two computations).',
     'Documented', 'Only the concentrated end is affected.', 'Higher precision or log-domain kernels.', 'Low'),
    ('B24', 'Process', 'Repository test suite', 'The repository\'s own pytest suite has 2 failures that exist on main (structure tests of an older script). On a login node it skips 24 tests (20 need a GPU, 4 need a data file that is not on the cluster); on a GPU node it gives 88 passed, 2 failed, 4 skipped.',
     'Tested (3 Nov)', 'tests/ on a login node and on a GPU node.', 'Fix or retire the two tests.', 'Low'),
    ('B25', 'Process', 'Per-seed results are not public', 'The per-seed folders stay on the cluster (aggregates of MIMIC-derived runs under the data-use agreement); the repository holds drivers and contrast tables.',
     'By design', 'External reproduction needs credentialed access.', 'Publish per-seed AUC tables if the agreement allows.', 'Low'),
    ('B26', 'Process', 'Numbers copied by hand between documents', 'The README numbers are filled by script and asserted by claim checks; the text of issue comments and of any summary page is written by hand from the same CSV files.',
     'Partly tested', 'Silent drift is possible between documents.', 'Generate the board datasets from the CSV files with a script.', 'Medium'),
]

WHY = {   # column "why it matters" for every row whose sixth field was an evidence pointer
    'B06': 'The study tests feature maps, not quantum resources.',
    'B13': 'p-values are slightly optimistic; quantified in patient_overlap.txt.',
    'B14': 'The hybrid lead could be a selected result.',
    'B15': 'Leakage or miscalibration would invalidate every contrast (control N1).',
    'B16': 'The "no advantage" statements are interval statements (control P1 repeats the planted control at 64 to 256 qubits).',
    'B17': 'A reader may take them as equivalence at a clinically relevant margin.',
    'B19': 'An error shared by the analyst and the agent would pass.',
    'B20': 'Results reproduce to about 0.001 on the affected cells.',
    'B21': 'A GPU-only fault would go undetected (closed by the GPU tests of 3 Nov).',
    'B22': 'Fixed-range angle circuits could benefit differently from classical kernels (control L1).',
    'B23': 'Only the concentrated end is affected.',
    'B24': 'A red test suite hides regressions.',
    'B25': 'External reproduction needs credentialed access.',
    'B26': 'Silent drift is possible between documents.',
}
B = [tuple(WHY.get(r[0], r[5]) if i == 5 else v for i, v in enumerate(r)) for r in B]

T = [
    ('T01', 'Projected-kernel Bloch vectors of the product-state circuit', 'test_pqk_mps.py: against the statevector simulator, 1 to 10 qubits, finite at 256', 'Pass, 1.6e-15'),
    ('T02', 'Matrix-product-state simulator (norms, fidelity Gram, Bloch vectors; ZZ and hardware-efficient circuits)', 'test_mps_general.py: against the exact simulator up to 10 qubits', 'Pass, 1.2e-14'),
    ('T03', 'GPU against CPU kernels', 'test_gpu_vs_cpu.py and test_mps_general.py gpu on a GPU node', '@GPU'),
    ('T04', 'Feature maps of the public-data replication', 'test_q2sar_kernels.py: against independently built qiskit circuits', 'Pass, 1.1e-15'),
    ('T05', 'Two-qubit reduced-state features', 'test_pair_features.py: against Pauli strings, the one-qubit code and qiskit partial traces', 'Pass, 6.7e-16'),
    ('T06', 'Median-calibrated kernels, search tie-breaking, exponential footing', 'test_new_controls.py (synthetic data)', 'Pass'),
    ('T07', 'Exact sign-flip p, Holm, bootstrap interval', 'test_new_controls.py: against scipy\'s exact permutation test and a step-down reference; equal in three aggregators; 88 percent coverage; 4.8 percent false positives under the null', 'Pass'),
    ('T08', 'Every cited number against the files', 'check_readme_claims.py (116 claims) and fill_readme.py --check (all macros resolve)', 'Pass'),
    ('T09', 'Aggregation is reproducible', 'aggregate_b.py rerun on 3 Nov: every table identical', 'Pass'),
    ('T10', 'Pipeline reproduces stored values', 'Recomputation in H1, H2 and E1 (6,800, 6,800 and 240 values)', 'Pass, except near-tie exceptions (B20)'),
    ('T11', 'No fitted step uses test rows or test labels', 'Independent audit by code reading; MinMax on train plus test features is label-free and disclosed', 'Pass; empirical check in N1'),
    ('T12', 'No patient in both training and test rows of a split', 'patient_overlap.py: no seed file repeats a patient', 'Pass, 0 of 40 files'),
    ('T13', 'Negative control: the pipeline returns chance on permuted labels', 'Control N1 (240 runs)', '@N1'),
    ('T14', 'Positive control at 4 to 12 qubits', 'C1 planted-signal control', 'Done; capped by the AUC ceiling'),
    ('T15', 'Positive control at 64 to 256 qubits', 'Control P1', '@P1'),
    ('T16', 'Grid truncation of the tuned kernels', 'E1 (projected kernel of the product-state circuit) and E2 (entangling circuits)', '@E2'),
    ('T17', 'Effect of the transductive MinMax step', 'Control L1', '@L1'),
    ('T18', 'Repository pytest suite', 'tests/ on a login node and on a GPU node', '@GPU'),
    ('T19', 'Hamiltonian-evolution circuit of the matrix-product-state simulator (F1)', 'test_mps_fam.py: against qiskit statevectors, 4 to 10 qubits, 1 to 3 repetitions, CPU and GPU; a bond dimension below the exact one reports a discarded weight', 'Pass, 2.2e-14 (CPU), 9.5e-14 (GPU)'),
    ('T20', 'XGBoost comparator (XGB1)', 'run_xgb.py asserts that the q-feature and whole-embedding sets are on the same rows; its pairing with the stored B results is by (encoder, q, seed)', '@XGB1T'),
]

with open(f'{out_dir}/blindspots.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['id', 'area', 'blind_spot', 'detail', 'status', 'why_it_matters', 'next_step', 'priority'])
    for r in B:
        r = list(r)
        if r[4].startswith('@'):
            r[4] = STATUS[r[4][1:]]
        w.writerow(r)
with open(f'{out_dir}/tested.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['id', 'component', 'test', 'result'])
    for r in T:
        r = list(r)
        if r[3].startswith('@'):
            r[3] = STATUS[r[3][1:]]
        w.writerow(r)
print(len(B), 'blind spots,', len(T), 'tests')
