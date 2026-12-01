#!/usr/bin/env python3
"""Experiment A (post hoc): exact census counts of the MIMIC-CXR-JPG / MIMIC-IV eligible cohort
inside and outside the 42,837-patient pool, plus on-disk JPG verification.

PhysioNet DUA (strict): aggregates and counts only. Never prints or writes any subject_id,
study_id, dicom_id, hadm_id, image path, embedding, or per-row record.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import platform
import re
import stat
import sys
import time

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
REPO = os.path.dirname(RESULTS)

POOL_DIR = os.path.join(REPO, 'work', 's5_scale')
POOL_MEDSIGLIP = os.path.join(POOL_DIR, 'pool_medsiglip.npz')
POOL_RADDINO = os.path.join(POOL_DIR, 'pool_rad-dino.npz')

CXR_META = '/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-metadata.csv.gz'
CXR_CHEXPERT = '/orcd/pool/006/lceli_shared/data/mimic-cxr-labels/mimic-cxr-2.0.0-chexpert.csv.gz'
MIMICIV_31_ADM = '/orcd/pool/006/lceli_shared/mimic-iv-clinical-dua/physionet.org/files/mimiciv/3.1/hosp/admissions.csv.gz'
MIMICIV_31_PAT = '/orcd/pool/006/lceli_shared/mimic-iv-clinical-dua/physionet.org/files/mimiciv/3.1/hosp/patients.csv.gz'
MIMICIV_22_ADM = '/orcd/pool/006/lceli_shared/mimic-iv-clinical-dua/physionet.org/files/mimiciv/2.2/hosp/admissions.csv.gz'
IMG_ROOT = '/orcd/pool/006/lceli_shared/data/mimic-cxr-images/files/mimic-cxr-jpg/2.0.0/files'

SUBSET_SIZE = 2370
EXP_D_MIN_OUTSIDE = 11850
MIN_CELL_COUNT = 11

PATHOLOGY_COLS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion', 'Lung Opacity',
    'Pleural Effusion', 'Pleural Other', 'Pneumonia', 'Pneumothorax',
]

UUID_RE = re.compile(r'[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}', re.I)


def map_insurance_code(val):
    """Exact mapping from pre-processing/get_2k_dataset_seeding_insurance-last.ipynb.
    Returns 1 for Private, 0 for Medicaid/Medicare, -1 for excluded/missing."""
    if pd.isna(val):
        return -1
    s = str(val).strip().lower()
    if s == 'private':
        return 1
    if s in ('medicaid', 'medicare'):
        return 0
    return -1


def jpg_exists_nonempty(sub_id, study_id, dicom_id):
    """Check regular non-empty JPG file on ORCD disk via single os.stat call."""
    s = str(int(sub_id))
    path = f'{IMG_ROOT}/p{s[:2]}/p{s}/s{int(study_id)}/{dicom_id}.jpg'
    try:
        st = os.stat(path)
        return stat.S_ISREG(st.st_mode) and st.st_size > 0
    except OSError:
        return False


def safe_share(num, den):
    if den == 0:
        return None
    return round(float(num) / float(den), 6)


def collapse_rare_counts(counts_dict, min_count=MIN_CELL_COUNT):
    """Collapse any non-zero category with count < min_count into OTHER_RARE for DUA safety."""
    kept = {}
    rare_sum = 0
    rare_cats = 0
    for k, v in counts_dict.items():
        iv = int(v)
        if 0 < iv < min_count:
            rare_sum += iv
            rare_cats += 1
        elif iv >= min_count:
            kept[str(k)] = iv
    if rare_sum > 0:
        kept['OTHER_RARE'] = kept.get('OTHER_RARE', 0) + rare_sum
    return kept, rare_cats


def atomic_write_json(path, obj):
    text = json.dumps(obj, indent=2, sort_keys=False)
    assert UUID_RE.search(text) is None, 'DUA check failed: UUID pattern detected in output'
    assert '\u2014' not in text and '\u2013' not in text, 'Dash hygiene check failed'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.tmp.{os.getpid()}'
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    os.replace(tmp, path)


def check_pool_jpg_worker(item):
    sub_id, study_id, dicom_id = item
    return jpg_exists_nonempty(sub_id, study_id, dicom_id)


def check_patient_jpg_worker(args):
    """Exact patient-level on-disk JPG availability using early exit and local stat cache.
    rows: list of (study_id, dicom_id, is_frontal, has_chexpert, is_chex_clean, inside_valid_adm)
    in metadata file order."""
    sub_id, rows = args
    cache = {}

    def has_jpg(study_id, dicom_id):
        key = (study_id, dicom_id)
        val = cache.get(key)
        if val is None:
            val = jpg_exists_nonempty(sub_id, study_id, dicom_id)
            cache[key] = val
        return val

    first_jpg = has_jpg(rows[0][0], rows[0][1]) if rows else False

    first_frontal_jpg = False
    for r in rows:
        if r[2]:
            first_frontal_jpg = has_jpg(r[0], r[1])
            break

    def any_matching(pred):
        # Check already-cached positives first to avoid extra stat calls.
        for r in rows:
            if pred(r) and cache.get((r[0], r[1])) is True:
                return True
        for r in rows:
            if pred(r):
                if has_jpg(r[0], r[1]):
                    return True
        return False

    has_inside_adm_frontal_jpg = any_matching(lambda r: r[2] and r[5])
    has_frontal_chexpert_jpg = any_matching(lambda r: r[2] and r[3])
    has_frontal_jpg = any_matching(lambda r: r[2])
    has_chex_clean_jpg = any_matching(lambda r: r[4])
    has_any_jpg = any_matching(lambda r: True)

    return (
        sub_id,
        bool(first_jpg),
        bool(first_frontal_jpg),
        bool(has_any_jpg),
        bool(has_frontal_jpg),
        bool(has_frontal_chexpert_jpg),
        bool(has_chex_clean_jpg),
        bool(has_inside_adm_frontal_jpg),
    )


def summarize_insurance_table(adm_path, version_label, smoke_prefix=None):
    df = pd.read_csv(adm_path, usecols=['subject_id', 'insurance'])
    if smoke_prefix is not None:
        df = df[df['subject_id'].astype(str).str.startswith(smoke_prefix)].copy()
    raw_series = df['insurance'].fillna('MISSING').astype(str).str.strip()
    raw_counts, rare_raw = collapse_rare_counts(raw_series.value_counts().to_dict())
    n_rows = int(len(df))
    n_pat = int(df['subject_id'].nunique())

    # Patient-level counts per raw value (patients with at least one admission of that value)
    pat_counts_raw = {}
    for val in raw_counts.keys():
        if val == 'OTHER_RARE':
            continue
        pat_counts_raw[val] = int(df.loc[raw_series == val, 'subject_id'].nunique())

    mapped = df['insurance'].map(map_insurance_code)
    valid_df = df.loc[mapped >= 0, ['subject_id']].copy()
    valid_df['code'] = mapped.loc[mapped >= 0].astype(np.int64).values
    first_valid = valid_df.drop_duplicates(subset=['subject_id'], keep='first')
    return {
        'mimiciv_version': version_label,
        'admissions_rows': n_rows,
        'unique_patients_any_admission': n_pat,
        'valid_insurance_admission_rows': int(len(valid_df)),
        'unique_patients_valid_insurance': int(len(first_valid)),
        'first_valid_private_patients': int((first_valid['code'] == 1).sum()),
        'first_valid_medicaid_medicare_patients': int((first_valid['code'] == 0).sum()),
        'raw_value_row_counts': raw_counts,
        'raw_value_patient_counts': pat_counts_raw,
        'rare_raw_categories_collapsed': int(rare_raw),
    }


def run_counts(smoke=False, n_jobs=8):
    t0 = time.time()
    mode = 'smoke_p10' if smoke else 'full'
    smoke_prefix = '10' if smoke else None
    print(f'[pc_count] mode={mode} n_jobs={n_jobs} host={platform.node()}', flush=True)

    # 1. Load pool arrays (dicom_id and y only)
    p_ms = np.load(POOL_MEDSIGLIP)
    p_rd = np.load(POOL_RADDINO)
    ms_did = p_ms['dicom_id'].astype(str)
    rd_did = p_rd['dicom_id'].astype(str)
    ms_y = p_ms['y'].astype(np.int64)
    rd_y = p_rd['y'].astype(np.int64)
    assert np.array_equal(ms_did, rd_did), 'pool_medsiglip and pool_rad-dino dicom_id mismatch'
    assert np.array_equal(ms_y, rd_y), 'pool_medsiglip and pool_rad-dino y mismatch'
    pool_df = pd.DataFrame({'dicom_id': ms_did, 'pool_y': ms_y})
    assert pool_df['dicom_id'].is_unique, 'duplicate dicom_id in pool'
    print(f'[pc_count] loaded pool arrays: rows={len(pool_df)}', flush=True)

    # 2. Load full MIMIC-CXR-JPG metadata
    meta_raw = pd.read_csv(
        CXR_META,
        usecols=['dicom_id', 'subject_id', 'study_id', 'ViewPosition', 'StudyDate', 'StudyTime'],
    )
    n_meta_raw_rows = int(len(meta_raw))
    n_meta_raw_patients = int(meta_raw['subject_id'].dropna().nunique())

    if smoke_prefix is not None:
        meta_raw = meta_raw[meta_raw['subject_id'].astype('Int64').astype(str).str.startswith(smoke_prefix)].copy()
        n_meta_raw_rows = int(len(meta_raw))
        n_meta_raw_patients = int(meta_raw['subject_id'].dropna().nunique())

    meta = meta_raw.dropna(subset=['dicom_id', 'subject_id', 'study_id']).copy()
    meta['dicom_id'] = meta['dicom_id'].astype(str)
    meta['subject_id'] = meta['subject_id'].astype(np.int64)
    meta['study_id'] = meta['study_id'].astype(np.int64)
    n_meta_nonnull_rows = int(len(meta))
    n_meta_nonnull_patients = int(meta['subject_id'].nunique())

    meta = meta.drop_duplicates(subset=['dicom_id'], keep='first').reset_index(drop=True)
    n_meta_dedup_rows = int(len(meta))
    n_meta_dedup_patients = int(meta['subject_id'].nunique())

    # Parse StudyDateTime safely
    sd_num = pd.to_numeric(meta['StudyDate'], errors='coerce')
    st_num = pd.to_numeric(meta['StudyTime'], errors='coerce')
    ok_dt = sd_num.notna() & st_num.notna()
    dt_str = pd.Series(pd.NA, index=meta.index, dtype='object')
    dt_str.loc[ok_dt] = (
        sd_num.loc[ok_dt].astype(np.int64).astype(str)
        + st_num.loc[ok_dt].astype(np.int64).astype(str).str.zfill(6)
    )
    meta['study_dt'] = pd.to_datetime(dt_str, format='%Y%m%d%H%M%S', errors='coerce')
    meta['study_ns'] = np.where(meta['study_dt'].notna(), meta['study_dt'].astype('datetime64[ns]').astype('int64'), np.int64(-1))
    meta['study_year'] = np.where(sd_num.notna(), (sd_num // 10000).astype(float), np.nan)
    meta['view_clean'] = meta['ViewPosition'].fillna('MISSING').astype(str).str.strip()
    meta['is_frontal'] = meta['view_clean'].isin(['PA', 'AP'])

    # Map pool rows to metadata
    meta_by_did = meta.set_index('dicom_id')
    if smoke_prefix is not None:
        pool_df = pool_df[pool_df['dicom_id'].isin(meta_by_did.index)].copy().reset_index(drop=True)
    else:
        assert pool_df['dicom_id'].isin(meta_by_did.index).all(), 'some pool dicom_id missing from CXR metadata'

    pool_meta = meta_by_did.loc[pool_df['dicom_id']].reset_index()
    pool_df['subject_id'] = pool_meta['subject_id'].to_numpy(np.int64)
    pool_df['study_id'] = pool_meta['study_id'].to_numpy(np.int64)
    pool_df['view_clean'] = pool_meta['view_clean'].to_numpy()
    pool_df['is_frontal'] = pool_meta['is_frontal'].to_numpy(bool)
    pool_df['study_ns'] = pool_meta['study_ns'].to_numpy(np.int64)
    pool_df['study_year'] = pool_meta['study_year'].to_numpy(float)

    n_pool_rows = int(len(pool_df))
    n_pool_unique_patients = int(pool_df['subject_id'].nunique())
    assert n_pool_rows == n_pool_unique_patients, (n_pool_rows, n_pool_unique_patients)
    pool_sub_set = set(pool_df['subject_id'].tolist())
    pool_y_map = dict(zip(pool_df['subject_id'].tolist(), pool_df['pool_y'].tolist()))
    pool_study_ns_map = dict(zip(pool_df['subject_id'].tolist(), pool_df['study_ns'].tolist()))
    pool_study_year_map = dict(zip(pool_df['subject_id'].tolist(), pool_df['study_year'].tolist()))
    pool_is_frontal_map = dict(zip(pool_df['subject_id'].tolist(), pool_df['is_frontal'].tolist()))
    pool_study_id_map = dict(zip(pool_df['subject_id'].tolist(), pool_df['study_id'].tolist()))
    print(f'[pc_count] metadata rows={n_meta_dedup_rows} unique_patients={n_meta_dedup_patients} pool_rows={n_pool_rows}', flush=True)

    # 3. Load CheXpert labels
    chex = pd.read_csv(
        CXR_CHEXPERT,
        usecols=['subject_id', 'study_id', 'No Finding', 'Support Devices'] + PATHOLOGY_COLS,
    )
    if smoke_prefix is not None:
        chex = chex[chex['subject_id'].astype(str).str.startswith(smoke_prefix)].copy()
    chex = chex.drop_duplicates(subset=['subject_id', 'study_id'], keep='first').copy()
    chex['has_chexpert'] = True
    chex['has_pathology'] = (chex[PATHOLOGY_COLS].fillna(0).to_numpy() == 1).any(axis=1)
    has_sd = chex['Support Devices'].fillna(0).to_numpy() == 1
    has_nf = chex['No Finding'].fillna(0).to_numpy() == 1
    chex['is_support_only'] = has_sd & has_nf & (~chex['has_pathology'].to_numpy())
    chex_small = chex[['subject_id', 'study_id', 'has_chexpert', 'has_pathology', 'is_support_only']]

    meta = meta.merge(chex_small, on=['subject_id', 'study_id'], how='left')
    meta['has_chexpert'] = meta['has_chexpert'].fillna(False).astype(bool)
    meta['has_pathology'] = meta['has_pathology'].fillna(False).astype(bool)
    meta['is_support_only'] = meta['is_support_only'].fillna(False).astype(bool)
    meta['is_chex_clean'] = meta['has_chexpert'] & (~meta['is_support_only'])

    pool_df = pool_df.merge(chex_small, on=['subject_id', 'study_id'], how='left')
    pool_df['has_chexpert'] = pool_df['has_chexpert'].fillna(False).astype(bool)
    pool_df['has_pathology'] = pool_df['has_pathology'].fillna(False).astype(bool)
    pool_df['is_support_only'] = pool_df['is_support_only'].fillna(False).astype(bool)

    # 4. Summarize MIMIC-IV 3.1 and 2.2 raw insurance columns
    ins_summary_31 = summarize_insurance_table(MIMICIV_31_ADM, '3.1', smoke_prefix=smoke_prefix)
    ins_summary_22 = summarize_insurance_table(MIMICIV_22_ADM, '2.2', smoke_prefix=smoke_prefix)
    print(
        f"[pc_count] MIMIC-IV 3.1 adm_rows={ins_summary_31['admissions_rows']} valid_pat={ins_summary_31['unique_patients_valid_insurance']} "
        f"| 2.2 valid_pat={ins_summary_22['unique_patients_valid_insurance']}",
        flush=True,
    )

    # 5. Load MIMIC-IV 3.1 admissions and patients
    adm = pd.read_csv(
        MIMICIV_31_ADM,
        usecols=['subject_id', 'hadm_id', 'admittime', 'dischtime', 'insurance'],
    )
    if smoke_prefix is not None:
        adm = adm[adm['subject_id'].astype(str).str.startswith(smoke_prefix)].copy()
    adm['subject_id'] = adm['subject_id'].astype(np.int64)
    adm['ins_code'] = adm['insurance'].map(map_insurance_code).astype(np.int64)

    cxr_sub_set = set(meta['subject_id'].unique().tolist())
    adm_any_sub_set = set(adm['subject_id'].unique().tolist())

    # S0 (primary): file-order first valid admission per patient (exact notebook rule)
    adm_valid = adm[adm['ins_code'] >= 0].copy()
    adm_s0 = adm_valid.drop_duplicates(subset=['subject_id'], keep='first')
    ins_s0_map = dict(zip(adm_s0['subject_id'].tolist(), adm_s0['ins_code'].tolist()))

    # S7: chronological first valid admission per patient
    adm_valid_chrono = adm_valid.copy()
    adm_valid_chrono['admit_dt'] = pd.to_datetime(adm_valid_chrono['admittime'], errors='coerce')
    adm_valid_chrono = adm_valid_chrono.sort_values(['admit_dt', 'hadm_id'], kind='mergesort')
    adm_s7 = adm_valid_chrono.drop_duplicates(subset=['subject_id'], keep='first')
    ins_s7_map = dict(zip(adm_s7['subject_id'].tolist(), adm_s7['ins_code'].tolist()))

    # S9: patients whose valid admissions never switch between Private and Medicaid/Medicare
    n_distinct_valid_ins = adm_valid.groupby('subject_id')['ins_code'].nunique()
    consistent_sub_set = set(n_distinct_valid_ins[n_distinct_valid_ins == 1].index.tolist())

    # Load patients table for age and sex demographics
    pat = pd.read_csv(MIMICIV_31_PAT, usecols=['subject_id', 'gender', 'anchor_age', 'anchor_year'])
    if smoke_prefix is not None:
        pat = pat[pat['subject_id'].astype(str).str.startswith(smoke_prefix)].copy()
    pat = pat.drop_duplicates(subset=['subject_id'], keep='first').set_index('subject_id')

    # 6. Admission temporal matching for CXR patients (S5, S6, S6f, and pool diagnostics)
    adm_cxr = adm[adm['subject_id'].isin(cxr_sub_set)].copy()
    admit_dt = pd.to_datetime(adm_cxr['admittime'], errors='coerce')
    disch_dt = pd.to_datetime(adm_cxr['dischtime'], errors='coerce')
    adm_cxr['admit_ns'] = np.where(admit_dt.notna(), admit_dt.astype('datetime64[ns]').astype('int64'), np.int64(-1))
    adm_cxr['disch_ns'] = np.where(disch_dt.notna(), disch_dt.astype('datetime64[ns]').astype('int64'), np.int64(-1))

    adm_by_sub = {}
    for sub_id, grp in adm_cxr.groupby('subject_id', sort=False):
        adm_by_sub[int(sub_id)] = (
            grp['admit_ns'].to_numpy(np.int64),
            grp['disch_ns'].to_numpy(np.int64),
            grp['ins_code'].to_numpy(np.int64),
        )

    # Vectorized-style fast lookup of per-row study-inside-valid-admission and representative study per patient
    sub_arr = meta['subject_id'].to_numpy(np.int64)
    tns_arr = meta['study_ns'].to_numpy(np.int64)
    n_meta = len(meta)
    row_inside_any = np.zeros(n_meta, dtype=bool)
    row_inside_valid = np.zeros(n_meta, dtype=bool)
    row_inside_valid_ins = np.full(n_meta, -1, dtype=np.int64)

    for i in range(n_meta):
        t = tns_arr[i]
        if t < 0:
            continue
        tup = adm_by_sub.get(int(sub_arr[i]))
        if tup is None:
            continue
        a_ns, d_ns, ic = tup
        m_any = (a_ns >= 0) & (d_ns >= 0) & (a_ns <= t) & (d_ns >= t)
        if m_any.any():
            row_inside_any[i] = True
            m_val = m_any & (ic >= 0)
            if m_val.any():
                row_inside_valid[i] = True
                row_inside_valid_ins[i] = int(ic[m_val][0])

    meta['inside_any_adm'] = row_inside_any
    meta['inside_valid_adm'] = row_inside_valid
    meta['inside_valid_ins'] = row_inside_valid_ins

    # Earliest study per patient (for outside-pool representative study in S5 and demographics)
    meta_sorted_dt = meta.sort_values(['subject_id', 'study_dt', 'study_id', 'dicom_id'], kind='mergesort')
    first_dt_per_sub = meta_sorted_dt.drop_duplicates(subset=['subject_id'], keep='first')
    earliest_ns_map = dict(zip(first_dt_per_sub['subject_id'].tolist(), first_dt_per_sub['study_ns'].tolist()))
    earliest_year_map = dict(zip(first_dt_per_sub['subject_id'].tolist(), first_dt_per_sub['study_year'].tolist()))
    earliest_frontal_map = dict(zip(first_dt_per_sub['subject_id'].tolist(), first_dt_per_sub['is_frontal'].tolist()))
    earliest_has_chex_map = dict(zip(first_dt_per_sub['subject_id'].tolist(), first_dt_per_sub['has_chexpert'].tolist()))
    earliest_has_path_map = dict(zip(first_dt_per_sub['subject_id'].tolist(), first_dt_per_sub['has_pathology'].tolist()))

    # S5 (study-matched admission: containing admission, else nearest admittime)
    ins_s5_map = {}
    rep_inside_any_map = {}
    for sub_id in cxr_sub_set:
        tup = adm_by_sub.get(sub_id)
        if tup is None:
            rep_inside_any_map[sub_id] = False
            continue
        t = pool_study_ns_map.get(sub_id, earliest_ns_map.get(sub_id, -1))
        a_ns, d_ns, ic = tup
        if t < 0:
            rep_inside_any_map[sub_id] = False
            continue
        m_any = (a_ns >= 0) & (d_ns >= 0) & (a_ns <= t) & (d_ns >= t)
        if m_any.any():
            idx = int(np.flatnonzero(m_any)[0])
            rep_inside_any_map[sub_id] = True
            code = int(ic[idx])
        else:
            rep_inside_any_map[sub_id] = False
            valid_a = a_ns >= 0
            if not valid_a.any():
                continue
            diffs = np.where(valid_a, np.abs(a_ns - t), np.iinfo(np.int64).max)
            idx = int(np.argmin(diffs))
            code = int(ic[idx])
        if code >= 0:
            ins_s5_map[sub_id] = code

    # S6 (any study strictly inside a valid-insurance admission)
    s6_rows = meta_sorted_dt[meta_sorted_dt['inside_valid_adm']]
    s6_first = s6_rows.drop_duplicates(subset=['subject_id'], keep='first')
    ins_s6_map = dict(zip(s6_first['subject_id'].tolist(), s6_first['inside_valid_ins'].tolist()))
    # For pool patients whose pool row itself is inside a valid admission, prefer pool row's label
    pool_inside_lookup = meta.set_index('dicom_id').loc[pool_df['dicom_id']]
    pool_df['inside_any_adm'] = pool_inside_lookup['inside_any_adm'].to_numpy(bool)
    pool_df['inside_valid_adm'] = pool_inside_lookup['inside_valid_adm'].to_numpy(bool)
    pool_df['inside_valid_ins'] = pool_inside_lookup['inside_valid_ins'].to_numpy(np.int64)
    for sub_id, iv, iins in zip(pool_df['subject_id'], pool_df['inside_valid_adm'], pool_df['inside_valid_ins']):
        if iv:
            ins_s6_map[int(sub_id)] = int(iins)

    # S6f base patient set (before JPG filter: frontal study inside valid admission)
    s6f_rows = meta_sorted_dt[meta_sorted_dt['inside_valid_adm'] & meta_sorted_dt['is_frontal']]
    s6f_first = s6f_rows.drop_duplicates(subset=['subject_id'], keep='first')
    ins_s6f_base_map = dict(zip(s6f_first['subject_id'].tolist(), s6f_first['inside_valid_ins'].tolist()))
    for sub_id, iv, ifr, iins in zip(
        pool_df['subject_id'], pool_df['inside_valid_adm'], pool_df['is_frontal'], pool_df['inside_valid_ins']
    ):
        if iv and ifr:
            ins_s6f_base_map[int(sub_id)] = int(iins)

    # 7. Build eligible patient sets (pre-JPG)
    s0_subs = sorted(cxr_sub_set & set(ins_s0_map.keys()))
    s0_sub_set = set(s0_subs)

    # Sanity assertions: S5, S6, S7, S9 are subsets of S0
    assert set(ins_s5_map.keys()) <= s0_sub_set, 'S5 not subset of S0'
    assert set(ins_s6_map.keys()) <= s0_sub_set, 'S6 not subset of S0'
    assert set(ins_s6f_base_map.keys()) <= s0_sub_set, 'S6f not subset of S0'

    meta_s0 = meta[meta['subject_id'].isin(s0_sub_set)].copy()
    n_s0_image_rows = int(len(meta_s0))

    s1_sub_set = set(meta_s0.loc[meta_s0['is_frontal'], 'subject_id'].unique().tolist())
    s2_sub_set = set(meta_s0.loc[meta_s0['is_frontal'] & meta_s0['has_chexpert'], 'subject_id'].unique().tolist())
    s8_sub_set = set(meta_s0.loc[meta_s0['is_chex_clean'], 'subject_id'].unique().tolist())
    s9_sub_set = s0_sub_set & consistent_sub_set
    print(
        f'[pc_count] eligible pre-JPG: S0={len(s0_sub_set)} S1_frontal={len(s1_sub_set)} '
        f'S2_frontal_chex={len(s2_sub_set)} S5_matched={len(ins_s5_map)} S6_inside={len(ins_s6_map)}',
        flush=True,
    )

    # 8. On-disk JPG verification (exact pool dicom_ids + all S0 patients via early exit)
    t_jpg = time.time()
    pool_items = list(zip(
        pool_df['subject_id'].tolist(),
        pool_df['study_id'].tolist(),
        pool_df['dicom_id'].tolist(),
    ))
    with ThreadPoolExecutor(max_workers=n_jobs) as ex:
        pool_jpg_flags = list(ex.map(check_pool_jpg_worker, pool_items, chunksize=256))
    pool_df['jpg_exists'] = np.array(pool_jpg_flags, dtype=bool)
    pool_exact_jpg_map = dict(zip(pool_df['subject_id'].tolist(), pool_jpg_flags))
    print(
        f"[pc_count] pool exact JPG check done in {time.time() - t_jpg:.1f}s: "
        f"found={int(pool_df['jpg_exists'].sum())}/{len(pool_df)}",
        flush=True,
    )

    t_pat_jpg = time.time()
    # Group S0 rows by patient preserving metadata file order
    patient_tasks = []
    for sub_id, grp in meta_s0.groupby('subject_id', sort=False):
        rows = list(zip(
            grp['study_id'].tolist(),
            grp['dicom_id'].tolist(),
            grp['is_frontal'].tolist(),
            grp['has_chexpert'].tolist(),
            grp['is_chex_clean'].tolist(),
            grp['inside_valid_adm'].tolist(),
        ))
        patient_tasks.append((int(sub_id), rows))

    pat_jpg = {}
    with ThreadPoolExecutor(max_workers=n_jobs) as ex:
        for res in ex.map(check_patient_jpg_worker, patient_tasks, chunksize=128):
            pat_jpg[res[0]] = {
                'first_jpg': res[1],
                'first_frontal_jpg': res[2],
                'has_any_jpg': res[3],
                'has_frontal_jpg': res[4],
                'has_frontal_chexpert_jpg': res[5],
                'has_chex_clean_jpg': res[6],
                'has_inside_adm_frontal_jpg': res[7],
            }
    print(f'[pc_count] patient-level JPG check ({len(pat_jpg)} patients) done in {time.time() - t_pat_jpg:.1f}s', flush=True)

    # Post-JPG patient sets
    s3_sub_set = {s for s in s2_sub_set if pat_jpg[s]['has_frontal_chexpert_jpg']}
    s4_sub_set = {s for s in s0_sub_set if pat_jpg[s]['has_any_jpg']}
    s6f_sub_set = {s for s in ins_s6f_base_map.keys() if pat_jpg[s]['has_inside_adm_frontal_jpg']}

    # 9. Step-by-step funnel for primary definition S0
    meta_any_adm = meta[meta['subject_id'].isin(adm_any_sub_set)]
    s0_in_pool = s0_sub_set & pool_sub_set
    s0_outside = s0_sub_set - pool_sub_set
    s0_outside_jpg = {s for s in s0_outside if pat_jpg[s]['has_any_jpg']}
    s0_outside_frontal_jpg = {s for s in s0_outside if pat_jpg[s]['has_frontal_jpg']}

    funnel = [
        {
            'step': 1,
            'stage': 'mimic_cxr_metadata_raw',
            'description': 'All rows in mimic-cxr-2.0.0-metadata.csv.gz',
            'n_image_rows': n_meta_raw_rows,
            'n_unique_patients': n_meta_raw_patients,
        },
        {
            'step': 2,
            'stage': 'valid_ids_dedup_dicom',
            'description': 'Non-null dicom_id/subject_id/study_id and unique dicom_id',
            'n_image_rows': n_meta_dedup_rows,
            'n_unique_patients': n_meta_dedup_patients,
        },
        {
            'step': 3,
            'stage': 'inner_join_mimiciv31_any_admission',
            'description': 'Patients with at least one MIMIC-IV 3.1 hospital admission',
            'n_image_rows': int(len(meta_any_adm)),
            'n_unique_patients': int(meta_any_adm['subject_id'].nunique()),
        },
        {
            'step': 4,
            'stage': 'inner_join_mimiciv31_valid_insurance_S0',
            'description': 'Primary S0: MIMIC-IV 3.1 Private vs Medicaid/Medicare (Other/Unknown/missing excluded)',
            'n_image_rows': n_s0_image_rows,
            'n_unique_patients': int(len(s0_sub_set)),
        },
        {
            'step': 5,
            'stage': 'one_image_per_patient_S0',
            'description': 'Primary S0 eligible cohort collapsed to one row per patient',
            'n_image_rows': int(len(s0_sub_set)),
            'n_unique_patients': int(len(s0_sub_set)),
        },
        {
            'step': 6,
            'stage': 'in_pool_intersection_S0',
            'description': 'S0 eligible patients inside the 42,837-patient pool',
            'n_image_rows': int(len(s0_in_pool)),
            'n_unique_patients': int(len(s0_in_pool)),
        },
        {
            'step': 7,
            'stage': 'outside_pool_S0',
            'description': 'S0 eligible patients strictly outside the 42,837-patient pool',
            'n_image_rows': int(len(s0_outside)),
            'n_unique_patients': int(len(s0_outside)),
        },
        {
            'step': 8,
            'stage': 'outside_pool_S0_with_any_jpg',
            'description': 'Outside-pool S0 eligible patients with >= 1 non-empty JPG on ORCD',
            'n_image_rows': int(len(s0_outside_jpg)),
            'n_unique_patients': int(len(s0_outside_jpg)),
        },
        {
            'step': 9,
            'stage': 'outside_pool_S0_with_frontal_jpg',
            'description': 'Outside-pool S0 eligible patients with >= 1 frontal AP/PA non-empty JPG on ORCD',
            'n_image_rows': int(len(s0_outside_frontal_jpg)),
            'n_unique_patients': int(len(s0_outside_frontal_jpg)),
        },
    ]

    # 10. Coverage summary across Primary S0 and all sensitivities S1..S9
    definitions = [
        ('S0_notebook_all_views', True, 'Primary: MIMIC-CXR all views + MIMIC-IV 3.1 file-order first valid insurance', s0_sub_set, ins_s0_map, 'has_any_jpg'),
        ('S1_frontal_ap_pa', False, 'S0 restricted to frontal PA/AP views', s1_sub_set, ins_s0_map, 'has_frontal_jpg'),
        ('S2_frontal_chexpert', False, 'S1 + CheXpert label row present on (subject_id, study_id)', s2_sub_set, ins_s0_map, 'has_frontal_chexpert_jpg'),
        ('S3_frontal_chexpert_jpg', False, 'S2 + >= 1 eligible frontal CheXpert JPG on ORCD disk (strictest operational)', s3_sub_set, ins_s0_map, 'has_frontal_chexpert_jpg'),
        ('S4_all_views_jpg', False, 'S0 + >= 1 eligible JPG (any view) on ORCD disk', s4_sub_set, ins_s0_map, 'has_any_jpg'),
        ('S5_study_matched_adm_all_views', False, 'All views + study-matched containing/nearest admission has valid insurance (s8_meta rule)', set(ins_s5_map.keys()), ins_s5_map, 'has_any_jpg'),
        ('S6_inside_adm_all_views', False, 'All views + >= 1 CXR study strictly inside a valid-insurance admission', set(ins_s6_map.keys()), ins_s6_map, 'has_any_jpg'),
        ('S6f_inside_adm_frontal_jpg', False, 'S6 + frontal PA/AP view + non-empty JPG on ORCD disk', s6f_sub_set, ins_s6f_base_map, 'has_inside_adm_frontal_jpg'),
        ('S7_chrono_first_adm_all_views', False, 'S0 patient set using chronological first valid admission by (admittime, hadm_id)', s0_sub_set, ins_s7_map, 'has_any_jpg'),
        ('S8_all_views_chexpert_clean', False, 'S0 + CheXpert row + excluding Support Devices only with No Finding (Strategy 5 rule)', s8_sub_set, ins_s0_map, 'has_chex_clean_jpg'),
        ('S9_consistent_insurance_all_views', False, 'S0 restricted to patients whose valid admissions never switch insurance class', s9_sub_set, ins_s0_map, 'has_any_jpg'),
    ]

    coverage_rows = []
    for def_id, is_primary, desc, sub_set, label_map, def_jpg_key in definitions:
        in_pool = sub_set & pool_sub_set
        outside = sub_set - pool_sub_set

        tot_n = len(sub_set)
        in_n = len(in_pool)
        out_n = len(outside)
        pool_not_elig = n_pool_rows - in_n

        tot_priv = sum(1 for s in sub_set if label_map[s] == 1)
        tot_mm = tot_n - tot_priv

        in_priv_rec = sum(1 for s in in_pool if label_map[s] == 1)
        in_mm_rec = in_n - in_priv_rec
        in_priv_stored = sum(1 for s in in_pool if pool_y_map[s] == 1)
        in_mm_stored = in_n - in_priv_stored

        out_priv = sum(1 for s in outside if label_map[s] == 1)
        out_mm = out_n - out_priv

        in_pool_exact_jpg = sum(1 for s in in_pool if pool_exact_jpg_map[s])
        out_def_jpg = sum(1 for s in outside if pat_jpg[s][def_jpg_key])
        out_any_jpg = sum(1 for s in outside if pat_jpg[s]['has_any_jpg'])
        out_frontal_jpg = sum(1 for s in outside if pat_jpg[s]['has_frontal_jpg'])
        out_first_jpg = sum(1 for s in outside if pat_jpg[s]['first_jpg'])
        out_first_frontal_jpg = sum(1 for s in outside if pat_jpg[s]['first_frontal_jpg'])

        coverage_rows.append({
            'definition': def_id,
            'is_primary': bool(is_primary),
            'description': desc,
            'n_eligible_patients': int(tot_n),
            'n_pool_total': int(n_pool_rows),
            'n_in_pool_eligible': int(in_n),
            'n_pool_not_in_eligible': int(pool_not_elig),
            'n_outside_pool_eligible': int(out_n),
            'pool_coverage_share': safe_share(in_n, tot_n),
            'pool_total_over_eligible': safe_share(n_pool_rows, tot_n),
            'total_private_n': int(tot_priv),
            'total_medicaid_medicare_n': int(tot_mm),
            'total_private_share': safe_share(tot_priv, tot_n),
            'in_pool_reconstructed_private_n': int(in_priv_rec),
            'in_pool_reconstructed_medicaid_medicare_n': int(in_mm_rec),
            'in_pool_reconstructed_private_share': safe_share(in_priv_rec, in_n),
            'in_pool_stored_y_private_n': int(in_priv_stored),
            'in_pool_stored_y_medicaid_medicare_n': int(in_mm_stored),
            'in_pool_stored_y_private_share': safe_share(in_priv_stored, in_n),
            'outside_private_n': int(out_priv),
            'outside_medicaid_medicare_n': int(out_mm),
            'outside_private_share': safe_share(out_priv, out_n),
            'in_pool_exact_dicom_jpg_n': int(in_pool_exact_jpg),
            'in_pool_exact_dicom_jpg_share': safe_share(in_pool_exact_jpg, in_n),
            'outside_def_jpg_n': int(out_def_jpg),
            'outside_def_jpg_share': safe_share(out_def_jpg, out_n),
            'outside_any_jpg_n': int(out_any_jpg),
            'outside_any_jpg_share': safe_share(out_any_jpg, out_n),
            'outside_frontal_jpg_n': int(out_frontal_jpg),
            'outside_frontal_jpg_share': safe_share(out_frontal_jpg, out_n),
            'outside_first_dicom_jpg_n': int(out_first_jpg),
            'outside_first_dicom_jpg_share': safe_share(out_first_jpg, out_n),
            'outside_first_frontal_dicom_jpg_n': int(out_first_frontal_jpg),
            'outside_first_frontal_dicom_jpg_share': safe_share(out_first_frontal_jpg, out_n),
            'exp_d_threshold_11850_met': bool(out_def_jpg >= EXP_D_MIN_OUTSIDE),
            'max_disjoint_subsets_2370': int(out_def_jpg // SUBSET_SIZE),
        })

    # 11. Pool diagnostics (aggregates only)
    pool_view_counts, pool_rare_views = collapse_rare_counts(pool_df['view_clean'].value_counts().to_dict())
    pool_subs_list = pool_df['subject_id'].tolist()
    pool_y_list = pool_df['pool_y'].tolist()

    def agreement_stats(label_map):
        matched = 0
        agree = 0
        for s, py in zip(pool_subs_list, pool_y_list):
            if s in label_map:
                matched += 1
                if label_map[s] == py:
                    agree += 1
        return matched, agree, safe_share(agree, matched)

    s0_m, s0_a, s0_r = agreement_stats(ins_s0_map)
    s7_m, s7_a, s7_r = agreement_stats(ins_s7_map)
    s5_m, s5_a, s5_r = agreement_stats(ins_s5_map)
    s6_m, s6_a, s6_r = agreement_stats(ins_s6_map)

    pool_in_any_adm = sum(1 for s in pool_subs_list if s in adm_any_sub_set)
    pool_consistent_ins = sum(1 for s in pool_subs_list if s in consistent_sub_set)
    pool_switch_ins = s0_m - pool_consistent_ins
    pool_jpg_found = int(pool_df['jpg_exists'].sum())
    pool_jpg_missing = n_pool_rows - pool_jpg_found

    pool_diagnostics = {
        'pool_rows': n_pool_rows,
        'pool_unique_patients': n_pool_unique_patients,
        'pool_stored_y_private_n': int((pool_df['pool_y'] == 1).sum()),
        'pool_stored_y_medicaid_medicare_n': int((pool_df['pool_y'] == 0).sum()),
        'pool_stored_y_private_share': safe_share(int((pool_df['pool_y'] == 1).sum()), n_pool_rows),
        'pool_exact_dicom_jpg_found_n': pool_jpg_found,
        'pool_exact_dicom_jpg_missing_n': int(pool_jpg_missing),
        'pool_exact_dicom_jpg_found_share': safe_share(pool_jpg_found, n_pool_rows),
        'pool_frontal_ap_pa_n': int(pool_df['is_frontal'].sum()),
        'pool_frontal_ap_pa_share': safe_share(int(pool_df['is_frontal'].sum()), n_pool_rows),
        'pool_view_counts': pool_view_counts,
        'pool_rare_view_categories_collapsed': int(pool_rare_views),
        'pool_chexpert_present_n': int(pool_df['has_chexpert'].sum()),
        'pool_chexpert_present_share': safe_share(int(pool_df['has_chexpert'].sum()), n_pool_rows),
        'pool_chexpert_has_pathology_n': int(pool_df['has_pathology'].sum()),
        'pool_chexpert_has_pathology_share': safe_share(int(pool_df['has_pathology'].sum()), int(pool_df['has_chexpert'].sum())),
        'pool_chexpert_support_only_n': int(pool_df['is_support_only'].sum()),
        'pool_any_mimiciv31_admission_n': int(pool_in_any_adm),
        'pool_any_mimiciv31_admission_share': safe_share(pool_in_any_adm, n_pool_rows),
        'pool_inside_any_adm_n': int(pool_df['inside_any_adm'].sum()),
        'pool_inside_any_adm_share': safe_share(int(pool_df['inside_any_adm'].sum()), n_pool_rows),
        'pool_inside_valid_adm_n': int(pool_df['inside_valid_adm'].sum()),
        'pool_inside_valid_adm_share': safe_share(int(pool_df['inside_valid_adm'].sum()), n_pool_rows),
        'pool_consistent_valid_ins_n': int(pool_consistent_ins),
        'pool_switching_valid_ins_n': int(pool_switch_ins),
        'agree_S0_file_order_matched_n': int(s0_m),
        'agree_S0_file_order_agree_n': int(s0_a),
        'agree_S0_file_order_rate': s0_r,
        'agree_S7_chrono_first_matched_n': int(s7_m),
        'agree_S7_chrono_first_agree_n': int(s7_a),
        'agree_S7_chrono_first_rate': s7_r,
        'agree_S5_study_matched_matched_n': int(s5_m),
        'agree_S5_study_matched_agree_n': int(s5_a),
        'agree_S5_study_matched_rate': s5_r,
        'agree_S6_inside_adm_matched_n': int(s6_m),
        'agree_S6_inside_adm_agree_n': int(s6_a),
        'agree_S6_inside_adm_rate': s6_r,
    }

    # 12. Aggregate demographic/view/pathology group comparison: In-pool vs Outside-pool (S0 and S3)
    pat_gender_map = pat['gender'].to_dict()
    pat_age_map = pat['anchor_age'].to_dict()
    pat_ayear_map = pat['anchor_year'].to_dict()
    pool_chex_map = dict(zip(pool_df['subject_id'].tolist(), pool_df['has_chexpert'].tolist()))
    pool_path_map = dict(zip(pool_df['subject_id'].tolist(), pool_df['has_pathology'].tolist()))
    any_frontal_subs = set(meta_s0.loc[meta_s0['is_frontal'], 'subject_id'].unique().tolist())

    def summarize_group(def_name, group_name, subs, label_map, use_pool_rep):
        n = len(subs)
        if n == 0:
            return {'definition': def_name, 'group': group_name, 'n_patients': 0}
        priv_n = sum(1 for s in subs if label_map[s] == 1)
        ages = []
        sex_f = 0
        sex_n = 0
        rep_front = 0
        any_front = 0
        chex_n = 0
        path_n = 0
        for s in subs:
            if s in pat_gender_map and pd.notna(pat_gender_map[s]):
                sex_n += 1
                if str(pat_gender_map[s]).strip().upper() == 'F':
                    sex_f += 1
            sy = pool_study_year_map[s] if (use_pool_rep and s in pool_study_year_map) else earliest_year_map.get(s, np.nan)
            if s in pat_age_map and pd.notna(pat_age_map[s]) and pd.notna(pat_ayear_map[s]) and pd.notna(sy):
                ages.append(float(pat_age_map[s]) + (float(sy) - float(pat_ayear_map[s])))
            rf = pool_is_frontal_map[s] if (use_pool_rep and s in pool_is_frontal_map) else earliest_frontal_map.get(s, False)
            if rf:
                rep_front += 1
            if s in any_frontal_subs:
                any_front += 1
            hc = pool_chex_map[s] if (use_pool_rep and s in pool_chex_map) else earliest_has_chex_map.get(s, False)
            hp = pool_path_map[s] if (use_pool_rep and s in pool_path_map) else earliest_has_path_map.get(s, False)
            if hc:
                chex_n += 1
                if hp:
                    path_n += 1
        ages_arr = np.array(ages, dtype=float)
        return {
            'definition': def_name,
            'group': group_name,
            'n_patients': int(n),
            'private_n': int(priv_n),
            'private_share': safe_share(priv_n, n),
            'age_valid_n': int(len(ages_arr)),
            'age_mean': round(float(ages_arr.mean()), 3) if len(ages_arr) else None,
            'age_sd': round(float(ages_arr.std(ddof=1)), 3) if len(ages_arr) > 1 else None,
            'age_ge_65_share': safe_share(int((ages_arr >= 65.0).sum()), len(ages_arr)),
            'sex_valid_n': int(sex_n),
            'female_share': safe_share(sex_f, sex_n),
            'rep_study_frontal_share': safe_share(rep_front, n),
            'any_study_frontal_share': safe_share(any_front, n),
            'rep_study_chexpert_share': safe_share(chex_n, n),
            'rep_study_has_pathology_share': safe_share(path_n, chex_n),
        }

    group_comparison = []
    for def_name, sub_set in [('S0_notebook_all_views', s0_sub_set), ('S3_frontal_chexpert_jpg', s3_sub_set)]:
        in_p = sub_set & pool_sub_set
        out_p = sub_set - pool_sub_set
        group_comparison.append(summarize_group(def_name, 'all_eligible', sub_set, ins_s0_map, use_pool_rep=True))
        group_comparison.append(summarize_group(def_name, 'in_pool_eligible', in_p, ins_s0_map, use_pool_rep=True))
        group_comparison.append(summarize_group(def_name, 'outside_pool_eligible', out_p, ins_s0_map, use_pool_rep=False))

    elapsed = round(time.time() - t0, 2)
    payload = {
        'mode': mode,
        'smoke': bool(smoke),
        'smoke_prefix': smoke_prefix,
        'elapsed_sec': elapsed,
        'host': platform.node(),
        'n_jobs': int(n_jobs),
        'inputs': {
            'cxr_meta': CXR_META,
            'cxr_chexpert': CXR_CHEXPERT,
            'mimiciv_31_adm': MIMICIV_31_ADM,
            'mimiciv_31_pat': MIMICIV_31_PAT,
            'mimiciv_22_adm': MIMICIV_22_ADM,
            'img_root': IMG_ROOT,
            'pool_medsiglip': POOL_MEDSIGLIP,
            'pool_raddino': POOL_RADDINO,
        },
        'thresholds': {
            'subset_size': SUBSET_SIZE,
            'exp_d_min_outside': EXP_D_MIN_OUTSIDE,
            'min_cell_count': MIN_CELL_COUNT,
        },
        'mimiciv_insurance_versions': [ins_summary_31, ins_summary_22],
        'funnel': funnel,
        'coverage_summary': coverage_rows,
        'pool_diagnostics': pool_diagnostics,
        'group_comparison': group_comparison,
    }

    out_path = os.path.join(HERE, 'smoke', 'part_smoke.json') if smoke else os.path.join(HERE, 'parts', 'part_full.json')
    atomic_write_json(out_path, payload)

    s0_row = coverage_rows[0]
    s3_row = [r for r in coverage_rows if r['definition'] == 'S3_frontal_chexpert_jpg'][0]
    print(
        f"[pc_count] DONE mode={mode} elapsed={elapsed}s | "
        f"S0 eligible={s0_row['n_eligible_patients']} in_pool={s0_row['n_in_pool_eligible']} "
        f"outside={s0_row['n_outside_pool_eligible']} outside_jpg={s0_row['outside_def_jpg_n']} "
        f"pool_jpg={pool_jpg_found}/{n_pool_rows} | "
        f"S3 eligible={s3_row['n_eligible_patients']} outside_jpg={s3_row['outside_def_jpg_n']} "
        f"expD_S0={s0_row['exp_d_threshold_11850_met']} expD_S3={s3_row['exp_d_threshold_11850_met']}",
        flush=True,
    )
    return payload


def main():
    ap = argparse.ArgumentParser(description='Experiment A pool coverage census count (aggregates only).')
    ap.add_argument('--smoke', action='store_true', help='Run on p10 shard only, writing to smoke/part_smoke.json.')
    ap.add_argument('--n_jobs', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    args = ap.parse_args()
    run_counts(smoke=args.smoke, n_jobs=args.n_jobs)


if __name__ == '__main__':
    main()
