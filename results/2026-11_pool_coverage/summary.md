# Pool coverage summary (post hoc)

Source: `parts/part_full.json` (production count only; `smoke/` is never read).

## Headline numbers

- Primary eligible cohort (`S0_notebook_all_views`): **50,118** unique patients.
- Stored pool (`work/s5_scale/`): **42,837** unique patients (`Private`: 13,626, 31.81%).
- In-pool eligible intersection (`S0`): **42,837** patients (85.47% of `S0`; pool rows outside `S0`: 0).
- Strictly outside-pool eligible (`S0`): **7,281** patients; with >= 1 JPG on ORCD: **7,270** (99.85%); with >= 1 frontal PA/AP JPG: **6,364** (87.41%).
- Strictest operational cohort (`S3_frontal_chexpert_jpg`): **49,201** eligible, **42,837** in pool (87.07%), **6,364** outside pool with frontal CheXpert JPG.
- Exact pool JPG check on ORCD: **42,837 / 42,837** (100.00%; missing: 0).
- Experiment D / Tier 3b capacity check (`>= 11,850` outside-pool patients with JPG for 5 disjoint subsets of 2,370): `S0` = **False** (max 3 subsets); `S3` = **False** (max 2 subsets).

## Step-by-step funnel (Primary S0)

| Step | Stage | Image rows | Unique patients | Description |
|---:|---|---:|---:|---|
| 1 | `mimic_cxr_metadata_raw` | 377,110 | 65,379 | All rows in mimic-cxr-2.0.0-metadata.csv.gz |
| 2 | `valid_ids_dedup_dicom` | 377,110 | 65,379 | Non-null dicom_id/subject_id/study_id and unique dicom_id |
| 3 | `inner_join_mimiciv31_any_admission` | 332,116 | 51,851 | Patients with at least one MIMIC-IV 3.1 hospital admission |
| 4 | `inner_join_mimiciv31_valid_insurance_S0` | 324,839 | 50,118 | Primary S0: MIMIC-IV 3.1 Private vs Medicaid/Medicare (Other/Unknown/missing excluded) |
| 5 | `one_image_per_patient_S0` | 50,118 | 50,118 | Primary S0 eligible cohort collapsed to one row per patient |
| 6 | `in_pool_intersection_S0` | 42,837 | 42,837 | S0 eligible patients inside the 42,837-patient pool |
| 7 | `outside_pool_S0` | 7,281 | 7,281 | S0 eligible patients strictly outside the 42,837-patient pool |
| 8 | `outside_pool_S0_with_any_jpg` | 7,270 | 7,270 | Outside-pool S0 eligible patients with >= 1 non-empty JPG on ORCD |
| 9 | `outside_pool_S0_with_frontal_jpg` | 6,364 | 6,364 | Outside-pool S0 eligible patients with >= 1 frontal AP/PA non-empty JPG on ORCD |

## Coverage and class balance across definitions

| Definition | Eligible | In pool | Pool outside def | Outside pool | Pool share | Total Private | In-pool Private (rec / stored) | Outside Private | Outside JPG (def) | >= 11,850 | Max 2,370 subsets |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `S0_notebook_all_views` | 50,118 | 42,837 | 0 | 7,281 | 85.47% | 32.48% | 31.81% / 31.81% | 36.42% | 7,270 (99.85%) | False | 3 |
| `S1_frontal_ap_pa` | 49,212 | 42,837 | 0 | 6,375 | 87.05% | 32.31% | 31.81% / 31.81% | 35.70% | 6,364 (99.83%) | False | 2 |
| `S2_frontal_chexpert` | 49,212 | 42,837 | 0 | 6,375 | 87.05% | 32.31% | 31.81% / 31.81% | 35.70% | 6,364 (99.83%) | False | 2 |
| `S3_frontal_chexpert_jpg` | 49,201 | 42,837 | 0 | 6,364 | 87.07% | 32.32% | 31.81% / 31.81% | 35.73% | 6,364 (100.00%) | False | 2 |
| `S4_all_views_jpg` | 50,107 | 42,837 | 0 | 7,270 | 85.49% | 32.48% | 31.81% / 31.81% | 36.45% | 7,270 (100.00%) | False | 3 |
| `S5_study_matched_adm_all_views` | 49,548 | 42,524 | 313 | 7,024 | 85.82% | 32.89% | 32.02% / 31.86% | 38.15% | 7,013 (99.84%) | False | 2 |
| `S6_inside_adm_all_views` | 25,457 | 23,512 | 19,325 | 1,945 | 92.36% | 27.60% | 27.48% / 27.09% | 29.05% | 1,938 (99.64%) | False | 0 |
| `S6f_inside_adm_frontal_jpg` | 24,846 | 23,181 | 19,656 | 1,665 | 93.30% | 27.65% | 27.55% / 27.19% | 29.13% | 1,665 (100.00%) | False | 0 |
| `S7_chrono_first_adm_all_views` | 50,118 | 42,837 | 0 | 7,281 | 85.47% | 35.92% | 35.19% / 31.81% | 40.21% | 7,270 (99.85%) | False | 3 |
| `S8_all_views_chexpert_clean` | 49,483 | 42,324 | 513 | 7,159 | 85.53% | 32.41% | 31.74% / 31.74% | 36.40% | 7,148 (99.85%) | False | 3 |
| `S9_consistent_insurance_all_views` | 45,586 | 39,040 | 3,797 | 6,546 | 85.64% | 31.18% | 30.46% / 30.46% | 35.52% | 6,537 (99.86%) | False | 2 |

## Pool diagnostics (42,837 pool rows)

- Frontal PA/AP share in pool: 42,837 / 42,837 (100.00%).
- CheXpert label row present: 42,835 (100.00%); `has_pathology`: 48.99%; Support-Devices-only: 1,540.
- Study strictly inside any MIMIC-IV 3.1 admission: 17,289 (40.36%); inside a valid-insurance admission: 17,196 (40.14%).
- Label agreement of stored pool `y` with MIMIC-IV 3.1 rules: `S0` file-order first valid = 100.00% (42,837/42,837); `S7` chrono first valid = 95.52%; `S5` study-matched admission = 96.41%; `S6` inside-admission = 96.49%.

## Group comparison (In-pool versus Outside-pool)

| Definition | Group | Patients | Private | Age mean (SD) | Age >= 65 | Female | Rep. frontal | Any frontal | CheXpert pathology |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0_notebook_all_views` | `all_eligible` | 50,118 | 32.48% | 62.0 (18.3) | 47.78% | 52.62% | 92.82% | 98.19% | 46.85% |
| `S0_notebook_all_views` | `in_pool_eligible` | 42,837 | 31.81% | 62.7 (18.2) | 49.28% | 51.74% | 100.00% | 100.00% | 48.99% |
| `S0_notebook_all_views` | `outside_pool_eligible` | 7,281 | 36.42% | 57.9 (18.5) | 38.95% | 57.82% | 50.60% | 87.56% | 34.21% |
| `S3_frontal_chexpert_jpg` | `all_eligible` | 49,201 | 32.32% | 62.0 (18.4) | 47.77% | 52.50% | 94.54% | 100.00% | 47.03% |
| `S3_frontal_chexpert_jpg` | `in_pool_eligible` | 42,837 | 31.81% | 62.7 (18.2) | 49.28% | 51.74% | 100.00% | 100.00% | 48.99% |
| `S3_frontal_chexpert_jpg` | `outside_pool_eligible` | 6,364 | 35.73% | 57.3 (18.6) | 37.63% | 57.62% | 57.79% | 100.00% | 33.82% |

## MIMIC-IV raw insurance values (3.1 versus 2.2)

| MIMIC-IV | Raw insurance value | Admission rows | Row share | Unique patients |
|---|---|---:|---:|---:|
| 3.1 | `Medicare` | 244,576 | 44.79% | 91,245 |
| 3.1 | `Private` | 173,399 | 31.76% | 92,343 |
| 3.1 | `Medicaid` | 104,229 | 19.09% | 43,260 |
| 3.1 | `Other` | 14,006 | 2.57% | 9,034 |
| 3.1 | `MISSING` | 9,355 | 1.71% | 8,224 |
| 3.1 | `No charge` | 463 | 0.08% | 285 |
| 2.2 | `Other` | 229,341 | 53.18% | 116,468 |
| 2.2 | `Medicare` | 160,560 | 37.23% | 59,980 |
| 2.2 | `Medicaid` | 41,330 | 9.58% | 18,249 |
