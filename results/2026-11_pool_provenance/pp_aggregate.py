#!/usr/bin/env python
"""pp_aggregate.py: aggregate Step 0 provenance results from parts/ ONLY (never smoke/)."""
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(HERE, 'parts')
ENCODERS = ['medsiglip-v2', 'rad-dino']


def main():
    assert os.path.isdir(PARTS), f'missing {PARTS}'
    img_chk_path = os.path.join(PARTS, 'pool_image_check.json')
    assert os.path.exists(img_chk_path), 'missing parts/pool_image_check.json'
    with open(img_chk_path) as f:
        img_chk = json.load(f)

    recs = []
    for enc in ENCODERS:
        p = os.path.join(PARTS, f'prov_{enc}.json')
        assert os.path.exists(p), f'missing {p}'
        assert 'smoke' not in os.path.abspath(p).split(os.sep), 'refusing to read smoke/'
        with open(p) as f:
            r = json.load(f)
        assert r['role'] == 'primary' and r['sample_seed'] == 20261126 and r['n_sampled'] == 500
        recs.append(r)

    verdicts = {r['encoder']: r['verdict'] for r in recs}
    if all(v == 'BLOCKED' for v in verdicts.values()):
        overall = 'BLOCKED'
    elif all(v == 'CERTIFIED' for v in verdicts.values()):
        overall = 'CERTIFIED'
    else:
        overall = 'REEXTRACTED'

    rows = []
    for r in recs:
        row = {k: v for k, v in r.items() if not isinstance(v, dict)}
        if 'slow_processor_diagnostic' in r:
            sd = r['slow_processor_diagnostic']
            row['slow_proc_max_abs_diff'] = sd['max_abs_diff']
            row['slow_proc_mean_abs_diff'] = sd['mean_abs_diff']
            row['slow_proc_min_cosine'] = sd['min_cosine']
            row['slow_proc_mean_cosine'] = sd['mean_cosine']
        else:
            row['slow_proc_max_abs_diff'] = ''
            row['slow_proc_mean_abs_diff'] = ''
            row['slow_proc_min_cosine'] = ''
            row['slow_proc_mean_cosine'] = ''
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, 'provenance_summary.csv'), index=False)

    use_files = {
        'medsiglip-v2': 'work/s5_scale/pool_medsiglip.npz' if verdicts['medsiglip-v2'] != 'MISMATCH' else 'work/s5_scale/pool_medsiglip_reextracted.npz',
        'rad-dino': 'work/s5_scale/pool_rad-dino.npz' if verdicts['rad-dino'] != 'MISMATCH' else 'work/s5_scale/pool_rad-dino_reextracted.npz',
    }
    decision = {
        'status': 'COMPLETE',
        'role': 'post hoc',
        'sample_seed': 20261126,
        'n_sampled_per_encoder': 500,
        'pool_image_check': img_chk,
        'overall_outcome': overall,
        'encoder_verdicts': verdicts,
        'pool_files_to_use': use_files,
        'encoders': recs,
    }
    with open(os.path.join(HERE, 'decision.json'), 'w') as f:
        json.dump(decision, f, indent=2)

    lines = [
        '# Step 0 pool provenance summary (post hoc)',
        '',
        f"- Overall outcome: **{overall}**",
        f"- Full-pool JPGs on ORCD: `{img_chk['n_pool_images_found']} / {img_chk['n_pool_total']}` (`{img_chk['n_pool_images_missing']}` missing)",
        f"- Random sample: `N = 500` pool images (`SAMPLE_SEED = 20261126`)",
        '',
        '| Encoder | Checkpoint (revision) | Device | Found / Sampled | Min cosine | Mean cosine [90% boot CI] | Max abs diff | Mean abs diff | Verdict |',
        '|---|---|---|---|---|---|---|---|---|',
    ]
    for r in recs:
        rev8 = str(r['revision'])[:8]
        lines.append(
            f"| `{r['encoder']}` | `{r['checkpoint']}` (`{rev8}`) | `{r['gpu_name']}` | "
            f"`{r['n_sample_images_found']}/{r['n_sampled']}` | `{r['min_cosine']:.6f}` | "
            f"`{r['mean_cosine']:.7f} [{r['mean_cosine_boot_lo90']:.7f}, {r['mean_cosine_boot_hi90']:.7f}]` | "
            f"`{r['max_abs_diff']:.6f}` | `{r['mean_abs_diff']:.6f}` | **{r['verdict']}** |"
        )
    text = '\n'.join(lines) + '\n'
    assert chr(8212) not in text and chr(8211) not in text
    with open(os.path.join(HERE, 'summary.md'), 'w') as f:
        f.write(text)
    print(f'pp_aggregate complete: overall={overall} verdicts={verdicts}', flush=True)


if __name__ == '__main__':
    main()
