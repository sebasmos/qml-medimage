# Step 0 pool provenance summary (post hoc)

- Overall outcome: **CERTIFIED**
- Full-pool JPGs on ORCD: `42837 / 42837` (`0` missing)
- Random sample: `N = 500` pool images (`SAMPLE_SEED = 20261126`)

| Encoder | Checkpoint (revision) | Device | Found / Sampled | Min cosine | Mean cosine [90% boot CI] | Max abs diff | Mean abs diff | Verdict |
|---|---|---|---|---|---|---|---|---|
| `medsiglip-v2` | `google/medsiglip-448` (`9cea28a1`) | `cpu` | `500/500` | `0.999973` | `0.9999981 [0.9999978, 0.9999984]` | `0.005174` | `0.000165` | **CERTIFIED** |
| `rad-dino` | `microsoft/rad-dino` (`110cbc18`) | `cpu` | `500/500` | `0.999994` | `0.9999999 [0.9999998, 0.9999999]` | `0.007498` | `0.000063` | **CERTIFIED** |
