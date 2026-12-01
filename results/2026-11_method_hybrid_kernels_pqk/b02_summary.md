# B02a summary: six other chest-finding labels at q = 64, 128, 256 (readings of RUNBOOK row B02a applied mechanically)

Runs: 720 of 720 (labels: Atelectasis, Cardiomegaly, Lung Opacity, No Finding, Pleural Effusion, Support Devices); family of reading 1: 72 cells (6 contrasts x 12 label-by-encoder cells).

**Reading 1: some cells are ahead**: Lung Opacity / rad-dino: HB_cka_select minus C7t_cka_select +0.0088 (Holm p 0.003); No Finding / medsiglip-448-v2: HB_alignf minus C7t_alignf +0.0041 (Holm p 0.026); No Finding / medsiglip-448-v2: HB_cka_select minus C7t_cka_select +0.0040 (Holm p 0.035).

**Reading 2 (tie at 0.01: larger absolute end of the 90 percent interval at most 0.01):**

- pqk_cv minus rbf_cv: 12 of 12 cells tied; mean over cells -0.0001 (range -0.0030 to +0.0027).
- fid_cv minus rbf_cv: 12 of 12 cells tied; mean over cells -0.0003 (range -0.0029 to +0.0026).

**Reading 3 (alignment-weight lead, `HB_alignf` minus `C7t_alignf`; persists if the mean over the six labels is at least +0.002 and positive in at least 5 of 6 labels; does not persist if at most +0.001; otherwise inconclusive):**

- medsiglip-448-v2: mean over 6 labels +0.0027, positive in 5 of 6: **persists**.
- rad-dino: mean over 6 labels +0.0015, positive in 3 of 6: **inconclusive**.

## Contrasts per cell (q = 64, 128, 256 pooled per seed)

| label | encoder | contrast | seeds | mean | 90% interval | wins | p | Holm p |
|---|---|---|---|---|---|---|---|---|
| Atelectasis | medsiglip-448-v2 | HB_alignf minus C7t_alignf | 20 | +0.0062 | [+0.0022, +0.0102] | 14 | 0.0110 | 0.6826 |
| Atelectasis | rad-dino | HB_alignf minus C7t_alignf | 20 | +0.0004 | [-0.0025, +0.0033] | 9 | 0.4218 | 1.0000 |
| Cardiomegaly | medsiglip-448-v2 | HB_alignf minus C7t_alignf | 20 | +0.0019 | [-0.0019, +0.0057] | 10 | 0.2152 | 1.0000 |
| Cardiomegaly | rad-dino | HB_alignf minus C7t_alignf | 20 | +0.0040 | [+0.0018, +0.0063] | 16 | 0.0036 | 0.2393 |
| Lung Opacity | medsiglip-448-v2 | HB_alignf minus C7t_alignf | 20 | +0.0022 | [-0.0024, +0.0065] | 13 | 0.2106 | 1.0000 |
| Lung Opacity | rad-dino | HB_alignf minus C7t_alignf | 20 | +0.0078 | [+0.0038, +0.0116] | 17 | 0.0028 | 0.1926 |
| No Finding | medsiglip-448-v2 | HB_alignf minus C7t_alignf | 20 | +0.0041 | [+0.0025, +0.0057] | 16 | 0.0004 | 0.0265 |
| No Finding | rad-dino | HB_alignf minus C7t_alignf | 20 | -0.0024 | [-0.0039, -0.0010] | 5 | 0.9930 | 1.0000 |
| Pleural Effusion | medsiglip-448-v2 | HB_alignf minus C7t_alignf | 20 | +0.0021 | [+0.0003, +0.0040] | 15 | 0.0407 | 1.0000 |
| Pleural Effusion | rad-dino | HB_alignf minus C7t_alignf | 20 | -0.0003 | [-0.0016, +0.0011] | 13 | 0.6171 | 1.0000 |
| Support Devices | medsiglip-448-v2 | HB_alignf minus C7t_alignf | 20 | -0.0003 | [-0.0013, +0.0008] | 11 | 0.6570 | 1.0000 |
| Support Devices | rad-dino | HB_alignf minus C7t_alignf | 20 | -0.0007 | [-0.0024, +0.0012] | 8 | 0.7193 | 1.0000 |
| Atelectasis | medsiglip-448-v2 | HB_cka_select minus C7t_cka_select | 20 | +0.0068 | [+0.0029, +0.0107] | 15 | 0.0060 | 0.3867 |
| Atelectasis | rad-dino | HB_cka_select minus C7t_cka_select | 20 | +0.0025 | [-0.0007, +0.0060] | 10 | 0.1231 | 1.0000 |
| Cardiomegaly | medsiglip-448-v2 | HB_cka_select minus C7t_cka_select | 20 | +0.0034 | [-0.0009, +0.0076] | 12 | 0.1109 | 1.0000 |
| Cardiomegaly | rad-dino | HB_cka_select minus C7t_cka_select | 20 | +0.0053 | [+0.0029, +0.0076] | 16 | 0.0010 | 0.0710 |
| Lung Opacity | medsiglip-448-v2 | HB_cka_select minus C7t_cka_select | 20 | +0.0025 | [-0.0024, +0.0068] | 15 | 0.1995 | 1.0000 |
| Lung Opacity | rad-dino | HB_cka_select minus C7t_cka_select | 20 | +0.0088 | [+0.0061, +0.0115] | 19 | 0.0000 | 0.0034 |
| No Finding | medsiglip-448-v2 | HB_cka_select minus C7t_cka_select | 20 | +0.0040 | [+0.0024, +0.0056] | 16 | 0.0005 | 0.0351 |
| No Finding | rad-dino | HB_cka_select minus C7t_cka_select | 20 | -0.0023 | [-0.0037, -0.0009] | 5 | 0.9907 | 1.0000 |
| Pleural Effusion | medsiglip-448-v2 | HB_cka_select minus C7t_cka_select | 20 | +0.0025 | [+0.0006, +0.0044] | 15 | 0.0233 | 1.0000 |
| Pleural Effusion | rad-dino | HB_cka_select minus C7t_cka_select | 20 | -0.0013 | [-0.0029, +0.0003] | 7 | 0.8967 | 1.0000 |
| Support Devices | medsiglip-448-v2 | HB_cka_select minus C7t_cka_select | 20 | -0.0001 | [-0.0011, +0.0008] | 10 | 0.5750 | 1.0000 |
| Support Devices | rad-dino | HB_cka_select minus C7t_cka_select | 20 | -0.0002 | [-0.0022, +0.0018] | 8 | 0.5760 | 1.0000 |
| Atelectasis | medsiglip-448-v2 | HB_cv_select minus C7t_cv_select | 20 | -0.0009 | [-0.0032, +0.0013] | 10 | 0.7307 | 1.0000 |
| Atelectasis | rad-dino | HB_cv_select minus C7t_cv_select | 20 | +0.0004 | [-0.0016, +0.0025] | 9 | 0.3695 | 1.0000 |
| Cardiomegaly | medsiglip-448-v2 | HB_cv_select minus C7t_cv_select | 20 | -0.0013 | [-0.0029, +0.0003] | 5 | 0.8965 | 1.0000 |
| Cardiomegaly | rad-dino | HB_cv_select minus C7t_cv_select | 20 | +0.0030 | [+0.0004, +0.0062] | 11 | 0.0482 | 1.0000 |
| Lung Opacity | medsiglip-448-v2 | HB_cv_select minus C7t_cv_select | 20 | -0.0016 | [-0.0038, +0.0006] | 8 | 0.8655 | 1.0000 |
| Lung Opacity | rad-dino | HB_cv_select minus C7t_cv_select | 20 | +0.0026 | [+0.0007, +0.0045] | 13 | 0.0213 | 1.0000 |
| No Finding | medsiglip-448-v2 | HB_cv_select minus C7t_cv_select | 20 | +0.0009 | [-0.0001, +0.0018] | 12 | 0.0764 | 1.0000 |
| No Finding | rad-dino | HB_cv_select minus C7t_cv_select | 20 | +0.0007 | [-0.0005, +0.0018] | 12 | 0.1785 | 1.0000 |
| Pleural Effusion | medsiglip-448-v2 | HB_cv_select minus C7t_cv_select | 20 | -0.0028 | [-0.0048, -0.0007] | 5 | 0.9783 | 1.0000 |
| Pleural Effusion | rad-dino | HB_cv_select minus C7t_cv_select | 20 | +0.0016 | [-0.0000, +0.0032] | 12 | 0.0622 | 1.0000 |
| Support Devices | medsiglip-448-v2 | HB_cv_select minus C7t_cv_select | 20 | -0.0016 | [-0.0028, -0.0004] | 8 | 0.9773 | 1.0000 |
| Support Devices | rad-dino | HB_cv_select minus C7t_cv_select | 20 | +0.0027 | [+0.0012, +0.0043] | 16 | 0.0052 | 0.3377 |
| Atelectasis | medsiglip-448-v2 | HB_cv_select minus bar_cvsel | 20 | -0.0010 | [-0.0032, +0.0011] | 10 | 0.7716 | 1.0000 |
| Atelectasis | rad-dino | HB_cv_select minus bar_cvsel | 20 | -0.0017 | [-0.0040, +0.0009] | 6 | 0.8557 | 1.0000 |
| Cardiomegaly | medsiglip-448-v2 | HB_cv_select minus bar_cvsel | 20 | -0.0016 | [-0.0031, -0.0002] | 7 | 0.9539 | 1.0000 |
| Cardiomegaly | rad-dino | HB_cv_select minus bar_cvsel | 20 | +0.0023 | [-0.0005, +0.0057] | 11 | 0.1319 | 1.0000 |
| Lung Opacity | medsiglip-448-v2 | HB_cv_select minus bar_cvsel | 20 | -0.0020 | [-0.0043, +0.0003] | 7 | 0.9102 | 1.0000 |
| Lung Opacity | rad-dino | HB_cv_select minus bar_cvsel | 20 | +0.0017 | [-0.0004, +0.0036] | 13 | 0.1016 | 1.0000 |
| No Finding | medsiglip-448-v2 | HB_cv_select minus bar_cvsel | 20 | +0.0007 | [-0.0002, +0.0016] | 11 | 0.1318 | 1.0000 |
| No Finding | rad-dino | HB_cv_select minus bar_cvsel | 20 | +0.0004 | [-0.0009, +0.0015] | 13 | 0.3150 | 1.0000 |
| Pleural Effusion | medsiglip-448-v2 | HB_cv_select minus bar_cvsel | 20 | -0.0030 | [-0.0048, -0.0011] | 5 | 0.9916 | 1.0000 |
| Pleural Effusion | rad-dino | HB_cv_select minus bar_cvsel | 20 | +0.0007 | [-0.0011, +0.0025] | 10 | 0.2571 | 1.0000 |
| Support Devices | medsiglip-448-v2 | HB_cv_select minus bar_cvsel | 20 | -0.0019 | [-0.0031, -0.0008] | 6 | 0.9938 | 1.0000 |
| Support Devices | rad-dino | HB_cv_select minus bar_cvsel | 20 | +0.0019 | [+0.0005, +0.0035] | 14 | 0.0252 | 1.0000 |
| Atelectasis | medsiglip-448-v2 | fid_cv minus rbf_cv | 20 | +0.0003 | [-0.0019, +0.0026] | 13 | 0.4320 | 1.0000 |
| Atelectasis | rad-dino | fid_cv minus rbf_cv | 20 | -0.0009 | [-0.0023, +0.0003] | 8 | 0.8605 | 1.0000 |
| Cardiomegaly | medsiglip-448-v2 | fid_cv minus rbf_cv | 20 | -0.0010 | [-0.0026, +0.0007] | 8 | 0.8232 | 1.0000 |
| Cardiomegaly | rad-dino | fid_cv minus rbf_cv | 20 | -0.0011 | [-0.0025, +0.0003] | 7 | 0.8862 | 1.0000 |
| Lung Opacity | medsiglip-448-v2 | fid_cv minus rbf_cv | 20 | -0.0029 | [-0.0046, -0.0013] | 5 | 0.9974 | 1.0000 |
| Lung Opacity | rad-dino | fid_cv minus rbf_cv | 20 | +0.0026 | [+0.0008, +0.0045] | 15 | 0.0166 | 1.0000 |
| No Finding | medsiglip-448-v2 | fid_cv minus rbf_cv | 20 | +0.0005 | [-0.0001, +0.0013] | 11 | 0.1107 | 1.0000 |
| No Finding | rad-dino | fid_cv minus rbf_cv | 20 | +0.0006 | [-0.0001, +0.0013] | 14 | 0.1053 | 1.0000 |
| Pleural Effusion | medsiglip-448-v2 | fid_cv minus rbf_cv | 20 | -0.0022 | [-0.0040, -0.0005] | 3 | 0.9756 | 1.0000 |
| Pleural Effusion | rad-dino | fid_cv minus rbf_cv | 20 | +0.0009 | [-0.0004, +0.0022] | 10 | 0.1581 | 1.0000 |
| Support Devices | medsiglip-448-v2 | fid_cv minus rbf_cv | 20 | -0.0005 | [-0.0018, +0.0008] | 10 | 0.7163 | 1.0000 |
| Support Devices | rad-dino | fid_cv minus rbf_cv | 20 | +0.0002 | [-0.0003, +0.0007] | 11 | 0.2742 | 1.0000 |
| Atelectasis | medsiglip-448-v2 | pqk_cv minus rbf_cv | 20 | -0.0009 | [-0.0030, +0.0012] | 11 | 0.7421 | 1.0000 |
| Atelectasis | rad-dino | pqk_cv minus rbf_cv | 20 | -0.0001 | [-0.0017, +0.0017] | 8 | 0.5236 | 1.0000 |
| Cardiomegaly | medsiglip-448-v2 | pqk_cv minus rbf_cv | 20 | -0.0015 | [-0.0032, +0.0003] | 5 | 0.9042 | 1.0000 |
| Cardiomegaly | rad-dino | pqk_cv minus rbf_cv | 20 | +0.0016 | [-0.0007, +0.0042] | 9 | 0.1586 | 1.0000 |
| Lung Opacity | medsiglip-448-v2 | pqk_cv minus rbf_cv | 20 | -0.0027 | [-0.0060, +0.0002] | 7 | 0.9117 | 1.0000 |
| Lung Opacity | rad-dino | pqk_cv minus rbf_cv | 20 | +0.0027 | [+0.0006, +0.0048] | 12 | 0.0298 | 1.0000 |
| No Finding | medsiglip-448-v2 | pqk_cv minus rbf_cv | 20 | +0.0014 | [+0.0005, +0.0022] | 16 | 0.0085 | 0.5331 |
| No Finding | rad-dino | pqk_cv minus rbf_cv | 20 | -0.0007 | [-0.0021, +0.0007] | 10 | 0.7691 | 1.0000 |
| Pleural Effusion | medsiglip-448-v2 | pqk_cv minus rbf_cv | 20 | -0.0030 | [-0.0052, -0.0008] | 6 | 0.9813 | 1.0000 |
| Pleural Effusion | rad-dino | pqk_cv minus rbf_cv | 20 | +0.0003 | [-0.0013, +0.0018] | 9 | 0.3999 | 1.0000 |
| Support Devices | medsiglip-448-v2 | pqk_cv minus rbf_cv | 20 | -0.0010 | [-0.0025, +0.0005] | 7 | 0.8446 | 1.0000 |
| Support Devices | rad-dino | pqk_cv minus rbf_cv | 20 | +0.0025 | [+0.0011, +0.0039] | 16 | 0.0045 | 0.2956 |

## Reading 4 (informational, outside every reading): the same contrasts per q, and C3 at q = 4, 8, 12

| regime | contrast | mean over the 12 label-by-encoder cells | range of cell means |
|---|---|---|---|
| q = 64 | HB_cv_select minus bar_cvsel | -0.0007 | -0.0027 to +0.0017 |
| q = 64 | HB_cv_select minus C7t_cv_select | +0.0003 | -0.0025 to +0.0034 |
| q = 64 | HB_alignf minus C7t_alignf | +0.0022 | -0.0024 to +0.0084 |
| q = 64 | HB_cka_select minus C7t_cka_select | +0.0033 | -0.0020 to +0.0098 |
| q = 64 | pqk_cv minus rbf_cv | -0.0002 | -0.0021 to +0.0028 |
| q = 64 | fid_cv minus rbf_cv | -0.0004 | -0.0020 to +0.0011 |
| q = 128 | HB_cv_select minus bar_cvsel | -0.0002 | -0.0038 to +0.0025 |
| q = 128 | HB_cv_select minus C7t_cv_select | -0.0001 | -0.0038 to +0.0030 |
| q = 128 | HB_alignf minus C7t_alignf | +0.0018 | -0.0022 to +0.0064 |
| q = 128 | HB_cka_select minus C7t_cka_select | +0.0019 | -0.0019 to +0.0068 |
| q = 128 | pqk_cv minus rbf_cv | -0.0002 | -0.0040 to +0.0030 |
| q = 128 | fid_cv minus rbf_cv | -0.0005 | -0.0054 to +0.0040 |
| q = 256 | HB_cv_select minus bar_cvsel | +0.0000 | -0.0038 to +0.0053 |
| q = 256 | HB_cv_select minus C7t_cv_select | +0.0007 | -0.0036 to +0.0068 |
| q = 256 | HB_alignf minus C7t_alignf | +0.0023 | -0.0028 to +0.0095 |
| q = 256 | HB_cka_select minus C7t_cka_select | +0.0028 | -0.0031 to +0.0117 |
| q = 256 | pqk_cv minus rbf_cv | -0.0000 | -0.0064 to +0.0081 |
| q = 256 | fid_cv minus rbf_cv | +0.0000 | -0.0043 to +0.0053 |
| q = 4, 8, 12 (C3) | HB_cv_select minus bar_cvsel | -0.0005 | -0.0030 to +0.0025 |
| q = 4, 8, 12 (C3) | HB_cv_select minus C7t_cv_select | -0.0000 | -0.0031 to +0.0032 |
| q = 4, 8, 12 (C3) | HB_alignf minus C7t_alignf | +0.0015 | -0.0016 to +0.0063 |
| q = 4, 8, 12 (C3) | HB_cka_select minus C7t_cka_select | +0.0013 | -0.0022 to +0.0067 |
| q = 4, 8, 12 (C3) | pqk_cv minus rbf_cv | -0.0010 | -0.0042 to +0.0035 |
| q = 4, 8, 12 (C3) | fid_cv minus rbf_cv | -0.0003 | -0.0019 to +0.0006 |

