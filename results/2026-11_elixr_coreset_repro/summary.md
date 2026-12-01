# ELIXR-C Verification and Conditional DeepCore Selection Summary (post hoc)

Source: production `parts/` only (`smoke/` is never read). Strict PhysioNet DUA: aggregate metrics only.

## Step 2 Verification Against Stored `clip-biomed-embeddings/`

- Model: `google/cxr-foundation` @ `e5af8ea44a17bad5504f7e485388d6b05786860f` (`elixr-c-v2-pooled`, shape `8 x 8 x 1376`).
- Reference: `MITCriticalData/qml-mimic-cxr-embeddings` @ `106e53ce3d31093ad26930f8ec352c355d69d33f` (`seed_0` Type 9 and Type 11 parquets).
- Pre-registered gate status: **`MISMATCH`**.

| Source | Stored rows | JPG found | Verified | Non-finite | Min cos | p05 cos | Median cos | Mean cos | p95 cos | Max cos | Share > 0.99 | Share > 0.999 | Mean rel L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pooled_unique` | 4598 | 4597 | 4597 | 0 | 0.733310 | 0.912162 | 0.953975 | 0.950170 | 0.975982 | 0.989904 | 0.000000 | 0.000000 | 0.315884 |
| `seed_0_type9` | 2371 | 2370 | 2370 | 0 | 0.733310 | 0.914402 | 0.954470 | 0.950881 | 0.976382 | 0.988626 | 0.000000 | 0.000000 | 0.313753 |
| `seed_0_type11` | 2371 | 2371 | 2371 | 0 | 0.774350 | 0.909886 | 0.953395 | 0.949316 | 0.975290 | 0.989904 | 0.000000 | 0.000000 | 0.318455 |

## Step 3 Conditional DeepCore Selection

- **Not executed**: Step 2 verification returned `MISMATCH`, so full ELIXR-C extraction and DeepCore selection were skipped per the pre-registered RUNBOOK gate.
