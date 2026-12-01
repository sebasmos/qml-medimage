"""P2 (symmetry-covariant quantum kernel on unpooled echocardiography clip sets): shared paths and constants (RUNBOOK.md).

Per-row files (cohort, labels, splits, clip features, kernels, scores) live under PRIV, outside the clone, and never go to git.
Only aggregate tables are written into this folder."""
import itertools, os

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = os.environ.get("P2_PRIV", "/orcd/pool/005/sebasmos/p2_covariant")
B = "/orcd/pool/006/lceli_shared"
EMB = f"{B}/jepa-embeddings-mimiciv-echo/mimic-iv-echo-jepa-embeddings/vjepa2-vitl"   # one stored vector per clip (mean over tokens)
HOSP = f"{B}/mimic-iv-clinical-dua/physionet.org/files/mimiciv/3.1/hosp"

SEED = 20261115
TEST_FRAC, VAL_FRAC = 0.20, 0.25          # the pinned patient split of the P1 screen (same seed, same recipe)
TARGETS = ["hf_sub", "af", "hf_any"]
REPS = ["u4", "pv4"]                      # unordered clip-set elements; pseudo-view slots
V, BQ = 4, 3                              # 4 set elements x 3 qubits each = 12 qubits
Q = V * BQ
LAYERS = 2                                # encoding and coupling applied twice
MIN_CLIPS = 8                             # studies with fewer clips are dropped (4 non-empty groups needed)
PERMS = list(itertools.permutations(range(V)))   # the 24 elements of S_4

C_SVM = [1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3]          # every kernel machine, quantum and classical
C_LIN = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]       # logistic regressions
S_GRID = [0.3, 0.6, 1.2]                          # quantum: radians per standard deviation of an input
A_GRID = [0.3, 0.8]                               # quantum: coupling angle alpha
GAMMA_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]   # classical group-averaged RBF, on squared distances of the 12 inputs

# thresholds of the pre-screening gate, fixed in RUNBOOK.md before any accuracy was computed
G1_MIN_GAP = 0.03     # best nonlinear or set-based classical model minus the linear model on the pooled embedding, validation AUC
G2_MAX_CORR = 0.80    # correlation of -ln K_Q with the permutation-matched squared distance of the inputs
G2_MIN_G = 1.5        # geometric difference g(group-averaged RBF -> covariant quantum kernel)
G3_MIN_DROP = 0.015   # covariant kernel with couplings minus the same without couplings, validation AUC
