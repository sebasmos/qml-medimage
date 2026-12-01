#!/usr/bin/env python3
"""Experiment A (post hoc): aggregate production counts from parts/part_full.json ONLY
(never reads smoke/) into tracked CSV, JSON, and Markdown summary files.

PhysioNet DUA (strict): aggregates and counts only. Zero patient IDs, study IDs, dicom IDs,
image paths, embeddings, or per-row records. Zero em dashes or en dashes.
"""

import json
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS_FILE = os.path.join(HERE, 'parts', 'part_full.json')
UUID_RE = re.compile(r'[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}', re.I)


def check_clean_text(text, label):
    assert UUID_RE.search(text) is None, f'DUA check failed in {label}: UUID pattern detected'
    assert '\u2014' not in text and '\u2013' not in text, f'Dash check failed in {label}'


def atomic_write_text(path, text, label):
    check_clean_text(text, label)
    tmp = f'{path}.tmp.{os.getpid()}'
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write(text)
    os.replace(tmp, path)


def fmt_pct(x):
    if x is None or pd.isna(x):
        return 'n/a'
    return f'{100.0 * float(x):.2f}%'


def fmt_int(x):
    if x is None or pd.isna(x):
        return 'n/a'
    return f'{int(x):,}'


def aggregate():
    if not os.path.isfile(PARTS_FILE):
        raise FileNotFoundError(f'Production part file missing: {PARTS_FILE} (never reads smoke/)')

    with open(PARTS_FILE, 'r', encoding='utf-8') as f:
        raw_text = f.read()
    check_clean_text(raw_text, 'parts/part_full.json')
    data = json.loads(raw_text)

    assert data.get('mode') == 'full' and data.get('smoke') is False, (
        f"Refusing to aggregate non-full payload: mode={data.get('mode')} smoke={data.get('smoke')}"
    )

    # 1. funnel.csv
    funnel_df = pd.DataFrame(data['funnel'])
    atomic_write_text(os.path.join(HERE, 'funnel.csv'), funnel_df.to_csv(index=False), 'funnel.csv')

    # 2. coverage_summary.csv
    cov_df = pd.DataFrame(data['coverage_summary'])
    atomic_write_text(os.path.join(HERE, 'coverage_summary.csv'), cov_df.to_csv(index=False), 'coverage_summary.csv')

    # 3. pool_diagnostics.csv (flatten scalar metrics + view breakdown rows)
    pd_dict = data['pool_diagnostics']
    diag_rows = []
    for k, v in pd_dict.items():
        if isinstance(v, dict):
            for sub_k, sub_v in sorted(v.items(), key=lambda kv: (-int(kv[1]), kv[0])):
                diag_rows.append({'metric': f'{k}__{sub_k}', 'value': sub_v})
        else:
            diag_rows.append({'metric': k, 'value': v})
    diag_df = pd.DataFrame(diag_rows)
    atomic_write_text(os.path.join(HERE, 'pool_diagnostics.csv'), diag_df.to_csv(index=False), 'pool_diagnostics.csv')

    # 4. group_comparison.csv
    grp_df = pd.DataFrame(data['group_comparison'])
    atomic_write_text(os.path.join(HERE, 'group_comparison.csv'), grp_df.to_csv(index=False), 'group_comparison.csv')

    # 5. mimiciv_insurance_values.csv
    ins_rows = []
    for ver_obj in data['mimiciv_insurance_versions']:
        ver = ver_obj['mimiciv_version']
        total_rows = ver_obj['admissions_rows']
        pat_counts = ver_obj.get('raw_value_patient_counts', {})
        for raw_val, row_cnt in sorted(ver_obj['raw_value_row_counts'].items(), key=lambda kv: (-int(kv[1]), kv[0])):
            ins_rows.append({
                'mimiciv_version': ver,
                'raw_insurance_value': raw_val,
                'admissions_rows': int(row_cnt),
                'admissions_row_share': round(float(row_cnt) / float(total_rows), 6) if total_rows else None,
                'unique_patients_with_value': int(pat_counts[raw_val]) if raw_val in pat_counts else None,
            })
    ins_df = pd.DataFrame(ins_rows)
    atomic_write_text(
        os.path.join(HERE, 'mimiciv_insurance_values.csv'),
        ins_df.to_csv(index=False),
        'mimiciv_insurance_values.csv',
    )

    # 6. decision.json
    by_def = {r['definition']: r for r in data['coverage_summary']}
    s0 = by_def['S0_notebook_all_views']
    s1 = by_def['S1_frontal_ap_pa']
    s3 = by_def['S3_frontal_chexpert_jpg']
    s4 = by_def['S4_all_views_jpg']
    s5 = by_def['S5_study_matched_adm_all_views']
    s6 = by_def['S6_inside_adm_all_views']
    s6f = by_def['S6f_inside_adm_frontal_jpg']

    outside_counts = [r['n_outside_pool_eligible'] for r in data['coverage_summary']]
    outside_jpg_counts = [r['outside_def_jpg_n'] for r in data['coverage_summary']]
    cov_shares = [r['pool_coverage_share'] for r in data['coverage_summary'] if r['pool_coverage_share'] is not None]

    decision = {
        'experiment': '2026-11_pool_coverage',
        'status': 'post_hoc',
        'source_part_file': 'parts/part_full.json',
        'elapsed_sec': data['elapsed_sec'],
        'primary_definition': 'S0_notebook_all_views',
        'primary': {
            'n_eligible_patients': s0['n_eligible_patients'],
            'n_pool_total': s0['n_pool_total'],
            'n_in_pool_eligible': s0['n_in_pool_eligible'],
            'n_pool_not_in_eligible': s0['n_pool_not_in_eligible'],
            'n_outside_pool_eligible': s0['n_outside_pool_eligible'],
            'pool_coverage_share': s0['pool_coverage_share'],
            'total_private_share': s0['total_private_share'],
            'in_pool_reconstructed_private_share': s0['in_pool_reconstructed_private_share'],
            'in_pool_stored_y_private_share': s0['in_pool_stored_y_private_share'],
            'outside_private_share': s0['outside_private_share'],
            'outside_any_jpg_n': s0['outside_any_jpg_n'],
            'outside_any_jpg_share': s0['outside_any_jpg_share'],
            'outside_frontal_jpg_n': s0['outside_frontal_jpg_n'],
            'outside_frontal_jpg_share': s0['outside_frontal_jpg_share'],
            'exp_d_threshold_11850_met': s0['exp_d_threshold_11850_met'],
            'max_disjoint_subsets_2370': s0['max_disjoint_subsets_2370'],
        },
        'strictest_operational_S3_frontal_chexpert_jpg': {
            'n_eligible_patients': s3['n_eligible_patients'],
            'n_in_pool_eligible': s3['n_in_pool_eligible'],
            'n_pool_not_in_eligible': s3['n_pool_not_in_eligible'],
            'n_outside_pool_eligible': s3['n_outside_pool_eligible'],
            'pool_coverage_share': s3['pool_coverage_share'],
            'total_private_share': s3['total_private_share'],
            'outside_private_share': s3['outside_private_share'],
            'outside_def_jpg_n': s3['outside_def_jpg_n'],
            'exp_d_threshold_11850_met': s3['exp_d_threshold_11850_met'],
            'max_disjoint_subsets_2370': s3['max_disjoint_subsets_2370'],
        },
        'pool_jpg_check': {
            'pool_rows': pd_dict['pool_rows'],
            'pool_exact_dicom_jpg_found_n': pd_dict['pool_exact_dicom_jpg_found_n'],
            'pool_exact_dicom_jpg_missing_n': pd_dict['pool_exact_dicom_jpg_missing_n'],
            'pool_exact_dicom_jpg_found_share': pd_dict['pool_exact_dicom_jpg_found_share'],
            'pool_images_exist_for_exp_c': bool(pd_dict['pool_exact_dicom_jpg_found_n'] > 0),
            'pool_images_100pct_present': bool(pd_dict['pool_exact_dicom_jpg_missing_n'] == 0),
            'img_root': data['inputs']['img_root'],
        },
        'pool_label_agreement_with_mimiciv31': {
            'S0_file_order_rate': pd_dict['agree_S0_file_order_rate'],
            'S7_chrono_first_rate': pd_dict['agree_S7_chrono_first_rate'],
            'S5_study_matched_rate': pd_dict['agree_S5_study_matched_rate'],
            'S6_inside_adm_rate': pd_dict['agree_S6_inside_adm_rate'],
        },
        'sensitivity_range': {
            'n_definitions': len(data['coverage_summary']),
            'outside_eligible_min': int(min(outside_counts)),
            'outside_eligible_max': int(max(outside_counts)),
            'outside_def_jpg_min': int(min(outside_jpg_counts)),
            'outside_def_jpg_max': int(max(outside_jpg_counts)),
            'pool_coverage_share_min': min(cov_shares),
            'pool_coverage_share_max': max(cov_shares),
            'definitions_meeting_11850': [
                r['definition'] for r in data['coverage_summary'] if r['exp_d_threshold_11850_met']
            ],
            'definitions_below_11850': [
                r['definition'] for r in data['coverage_summary'] if not r['exp_d_threshold_11850_met']
            ],
            's1_frontal_outside_jpg_n': s1['outside_def_jpg_n'],
            's4_all_views_jpg_outside_jpg_n': s4['outside_def_jpg_n'],
            's5_study_matched_outside_jpg_n': s5['outside_def_jpg_n'],
            's6_inside_adm_outside_jpg_n': s6['outside_def_jpg_n'],
            's6f_inside_adm_frontal_jpg_outside_jpg_n': s6f['outside_def_jpg_n'],
        },
        'dua_checks_passed': True,
    }
    atomic_write_text(
        os.path.join(HERE, 'decision.json'),
        json.dumps(decision, indent=2) + '\n',
        'decision.json',
    )

    # 7. summary.md
    lines = [
        '# Pool coverage summary (post hoc)',
        '',
        'Source: `parts/part_full.json` (production count only; `smoke/` is never read).',
        '',
        '## Headline numbers',
        '',
        f"- Primary eligible cohort (`S0_notebook_all_views`): **{fmt_int(s0['n_eligible_patients'])}** unique patients.",
        f"- Stored pool (`work/s5_scale/`): **{fmt_int(pd_dict['pool_rows'])}** unique patients (`Private`: {fmt_int(pd_dict['pool_stored_y_private_n'])}, {fmt_pct(pd_dict['pool_stored_y_private_share'])}).",
        f"- In-pool eligible intersection (`S0`): **{fmt_int(s0['n_in_pool_eligible'])}** patients ({fmt_pct(s0['pool_coverage_share'])} of `S0`; pool rows outside `S0`: {fmt_int(s0['n_pool_not_in_eligible'])}).",
        f"- Strictly outside-pool eligible (`S0`): **{fmt_int(s0['n_outside_pool_eligible'])}** patients; with >= 1 JPG on ORCD: **{fmt_int(s0['outside_any_jpg_n'])}** ({fmt_pct(s0['outside_any_jpg_share'])}); with >= 1 frontal PA/AP JPG: **{fmt_int(s0['outside_frontal_jpg_n'])}** ({fmt_pct(s0['outside_frontal_jpg_share'])}).",
        f"- Strictest operational cohort (`S3_frontal_chexpert_jpg`): **{fmt_int(s3['n_eligible_patients'])}** eligible, **{fmt_int(s3['n_in_pool_eligible'])}** in pool ({fmt_pct(s3['pool_coverage_share'])}), **{fmt_int(s3['n_outside_pool_eligible'])}** outside pool with frontal CheXpert JPG.",
        f"- Exact pool JPG check on ORCD: **{fmt_int(pd_dict['pool_exact_dicom_jpg_found_n'])} / {fmt_int(pd_dict['pool_rows'])}** ({fmt_pct(pd_dict['pool_exact_dicom_jpg_found_share'])}; missing: {fmt_int(pd_dict['pool_exact_dicom_jpg_missing_n'])}).",
        f"- Experiment D / Tier 3b capacity check (`>= 11,850` outside-pool patients with JPG for 5 disjoint subsets of 2,370): `S0` = **{s0['exp_d_threshold_11850_met']}** (max {s0['max_disjoint_subsets_2370']} subsets); `S3` = **{s3['exp_d_threshold_11850_met']}** (max {s3['max_disjoint_subsets_2370']} subsets).",
        '',
        '## Step-by-step funnel (Primary S0)',
        '',
        '| Step | Stage | Image rows | Unique patients | Description |',
        '|---:|---|---:|---:|---|',
    ]
    for row in data['funnel']:
        lines.append(
            f"| {row['step']} | `{row['stage']}` | {fmt_int(row['n_image_rows'])} | "
            f"{fmt_int(row['n_unique_patients'])} | {row['description']} |"
        )

    lines += [
        '',
        '## Coverage and class balance across definitions',
        '',
        '| Definition | Eligible | In pool | Pool outside def | Outside pool | Pool share | Total Private | In-pool Private (rec / stored) | Outside Private | Outside JPG (def) | >= 11,850 | Max 2,370 subsets |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|',
    ]
    for r in data['coverage_summary']:
        lines.append(
            f"| `{r['definition']}` | {fmt_int(r['n_eligible_patients'])} | {fmt_int(r['n_in_pool_eligible'])} | "
            f"{fmt_int(r['n_pool_not_in_eligible'])} | {fmt_int(r['n_outside_pool_eligible'])} | {fmt_pct(r['pool_coverage_share'])} | "
            f"{fmt_pct(r['total_private_share'])} | {fmt_pct(r['in_pool_reconstructed_private_share'])} / {fmt_pct(r['in_pool_stored_y_private_share'])} | "
            f"{fmt_pct(r['outside_private_share'])} | {fmt_int(r['outside_def_jpg_n'])} ({fmt_pct(r['outside_def_jpg_share'])}) | "
            f"{r['exp_d_threshold_11850_met']} | {r['max_disjoint_subsets_2370']} |"
        )

    lines += [
        '',
        '## Pool diagnostics (42,837 pool rows)',
        '',
        f"- Frontal PA/AP share in pool: {fmt_int(pd_dict['pool_frontal_ap_pa_n'])} / {fmt_int(pd_dict['pool_rows'])} ({fmt_pct(pd_dict['pool_frontal_ap_pa_share'])}).",
        f"- CheXpert label row present: {fmt_int(pd_dict['pool_chexpert_present_n'])} ({fmt_pct(pd_dict['pool_chexpert_present_share'])}); `has_pathology`: {fmt_pct(pd_dict['pool_chexpert_has_pathology_share'])}; Support-Devices-only: {fmt_int(pd_dict['pool_chexpert_support_only_n'])}.",
        f"- Study strictly inside any MIMIC-IV 3.1 admission: {fmt_int(pd_dict['pool_inside_any_adm_n'])} ({fmt_pct(pd_dict['pool_inside_any_adm_share'])}); inside a valid-insurance admission: {fmt_int(pd_dict['pool_inside_valid_adm_n'])} ({fmt_pct(pd_dict['pool_inside_valid_adm_share'])}).",
        f"- Label agreement of stored pool `y` with MIMIC-IV 3.1 rules: `S0` file-order first valid = {fmt_pct(pd_dict['agree_S0_file_order_rate'])} ({fmt_int(pd_dict['agree_S0_file_order_agree_n'])}/{fmt_int(pd_dict['agree_S0_file_order_matched_n'])}); `S7` chrono first valid = {fmt_pct(pd_dict['agree_S7_chrono_first_rate'])}; `S5` study-matched admission = {fmt_pct(pd_dict['agree_S5_study_matched_rate'])}; `S6` inside-admission = {fmt_pct(pd_dict['agree_S6_inside_adm_rate'])}.",
        '',
        '## Group comparison (In-pool versus Outside-pool)',
        '',
        '| Definition | Group | Patients | Private | Age mean (SD) | Age >= 65 | Female | Rep. frontal | Any frontal | CheXpert pathology |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for g in data['group_comparison']:
        age_str = f"{g['age_mean']:.1f} ({g['age_sd']:.1f})" if g.get('age_mean') is not None else 'n/a'
        lines.append(
            f"| `{g['definition']}` | `{g['group']}` | {fmt_int(g['n_patients'])} | {fmt_pct(g.get('private_share'))} | "
            f"{age_str} | {fmt_pct(g.get('age_ge_65_share'))} | {fmt_pct(g.get('female_share'))} | "
            f"{fmt_pct(g.get('rep_study_frontal_share'))} | {fmt_pct(g.get('any_study_frontal_share'))} | "
            f"{fmt_pct(g.get('rep_study_has_pathology_share'))} |"
        )

    lines += [
        '',
        '## MIMIC-IV raw insurance values (3.1 versus 2.2)',
        '',
        '| MIMIC-IV | Raw insurance value | Admission rows | Row share | Unique patients |',
        '|---|---|---:|---:|---:|',
    ]
    for row in ins_rows:
        lines.append(
            f"| {row['mimiciv_version']} | `{row['raw_insurance_value']}` | {fmt_int(row['admissions_rows'])} | "
            f"{fmt_pct(row['admissions_row_share'])} | {fmt_int(row['unique_patients_with_value'])} |"
        )
    lines.append('')

    atomic_write_text(os.path.join(HERE, 'summary.md'), '\n'.join(lines), 'summary.md')
    print(
        f"[pc_aggregate] DONE: wrote 7 aggregate outputs from parts/part_full.json "
        f"(S0 eligible={s0['n_eligible_patients']}, outside={s0['n_outside_pool_eligible']}, "
        f"pool_jpg={pd_dict['pool_exact_dicom_jpg_found_n']}/{pd_dict['pool_rows']})",
        flush=True,
    )


if __name__ == '__main__':
    aggregate()
