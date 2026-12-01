"""P1 (driven quantum reservoir on echocardiography sequences): shared paths and constants (RUNBOOK.md).

Per-row files (cohort, labels, splits, clip lists, frame embeddings, reservoir features, scores) live under PRIV, outside the clone,
and never go to git. Only aggregate tables are written into this folder."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = os.environ.get("P1_PRIV", "/orcd/pool/005/sebasmos/p1_reservoir")
B = "/orcd/pool/006/lceli_shared"
EMB = f"{B}/jepa-embeddings-mimiciv-echo/mimic-iv-echo-jepa-embeddings/vjepa2-vitl"   # one stored vector per clip (mean over tokens)
MP4 = f"{B}/mimic-iv-echo-mp4"
HOSP = f"{B}/mimic-iv-clinical-dua/physionet.org/files/mimiciv/3.1/hosp"
CKPT = f"{B}/weights/vitl.pt"                                                          # V-JEPA 2 ViT-L, the encoder of the stored vectors
VJEPA_SP = "/home/sebasmos/.conda/envs/vjepa2-312/lib/python3.12/site-packages"

SEED = 20261115
K_CLIPS = 12          # clips per study for the frame-level representation R2 (evenly spaced in acquisition order)
N_FRAMES = 16         # frames per clip given to the encoder (tubelet 2, so 8 time steps)
T_R2 = 8
T_R1 = 24             # clips per study used as time steps in the clip-level representation R1
TEST_FRAC, VAL_FRAC = 0.20, 0.25
TARGETS = ["hf_sub", "af", "hf_any"]
Q = 8                 # qubits of the reservoir in the gate
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]

# thresholds of the pre-screening gate, fixed in RUNBOOK.md before any accuracy was computed
G1_MIN_GAP = 0.03     # nonlinear or temporal oracle minus best linear model, validation AUC
G2_MAX_CORR = 0.80    # correlation of reservoir-feature distances with pooled-input distances
G2_MIN_G = 1.5        # geometric difference g(RBF -> reservoir kernel)
G3_MIN_DROP = 0.015   # reservoir with couplings minus reservoir without couplings, validation AUC
