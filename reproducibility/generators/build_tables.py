#!/usr/bin/env python3
"""Generate tables/tab_*.tex of the paper from the aggregate files in ./data.

Every file in ./data is a copy of a tracked aggregate file of the code repository; data/MANIFEST.csv
gives its source path, md5 and commit, and sync_data.py refreshes and verifies the copies.  Run
    python3 sync_data.py && python3 build_tables.py && python3 check_tables.py && python3 check_numbers.py
A table whose data file is not there yet is skipped; tables/build_status.csv lists what was built,
skipped or failed, and tables/table_sources.csv lists the data files behind every table.
Standard library only.  Aggregates only (PhysioNet DUA): no rows, no identifiers.
"""
import csv, os, re, sys, math, collections
from decimal import Decimal
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import percent_format as _PF      # noqa: E402  (percent presentation, 24 Nov 2026)
# tables whose numbers are not proportions (similarities, relative errors, times, speed-ups): left in their own units
# Short legends of the four tables of the main text (writing pass of 24 Nov 2026); the long legends stay in the large version.
SHORT_LEGEND = {
    'main_bands': ('Family mean over encoders, qubit counts and ten seeds, with its 90\\% two-level interval over seeds and '
                   'test patients. Green and \\upmark: quantum kernel ahead (Holm-adjusted $p<0.05$, interval excluding zero); red '
                   'and \\downmark: behind; no shading: no difference detected, which is not a claim of equivalence. $\\star$ pre-specified '
                   'headline family; $\\dagger$ descriptive contrast. Band A: no class weights; all other rows: class weights on both sides. '
                   'Bands A, B and the last block average over 33 cells (three encoders, 11 qubit counts); Band C averages over 12 cells (MedSigLIP and RAD-DINO at $q \\in \\{4, 8, 16\\}$).'),
    'widegrid': ('Difference in test accuracy, quantum kernel SVM minus comparator, mean over 4 to 16 qubits and the seeds of the '
                 'column. Original: the pre-specified grids. Widened: a follow-up rerun with $C$ from $10^{-6}$ to $10^{6}$ and twelve '
                 'RBF bandwidths. Holm $p$: adjusted over the twelve feature maps. Green: ahead after correction; no shading: no difference detected.'),
    'lead_stages': ('Difference in test accuracy, tuned quantum kernel SVM minus the best classical model of the stage, mean over 4 '
                    'to 16 qubits. Each stage keeps what the stages above it added; the stages below the line are follow-up comparator controls '
                    '(Supplementary Section~\\ref{sec:widegrid}). Seeds ahead: of 20, MedSigLIP / RAD-DINO. The pre-specified floor of '
                    'the share of the original lead is \\pct{0.5}{50}. Green: ahead after adjustment over the twelve feature maps.'),
    'scale_v3': ('Quantum kernel SVM with the bandwidth rule (tuned $C$) minus the tuned RBF SVM, ten seeds. Near-zero share: '
                 'off-diagonal training-kernel entries below $10^{-3}$ at $\\beta=1$; full: one qubit per embedding dimension. '
                 'Results at a pre-specified margin of 0.03 F1, Holm-adjusted: unshaded: equivalent, dark red quantum kernel lower, '
                 'light shades and n.s.: inconclusive. AUC: the same contrast by AUC. F$_1$, joint: bandwidth and $C$ tuned jointly. '
                 'Gold: concentrated regime.'),
}
SHORT_LEGEND['multigpu'] = ('Speed-up: time of the kernel computation on one GPU divided by the time on the given number of GPUs; '
                            'efficiency: speed-up divided by the number of GPUs. Times exclude process start-up and the writing of '
                            'the kernel matrix. MPI: one rank per GPU on one node; split: separate one-GPU jobs. $^{\\dagger}$: an early H200 series on different nodes, whose one-GPU time is slower than the same-node series, so its speed-ups above 4 are not a gain from more GPUs.')
SHORT_KEEP = {'widegrid': 'Before the two follow-up comparator controls'}
FONT_OVERRIDE = {'exactness': '\\scriptsize', 'multigpu': '\\scriptsize'}
PCT_SKIP = {'smallangle', 'pitfall_embeddings', 'multigpu', 'gputypes', 'state_vector', 'exactness', 'crosscheck', 'legend'}
DATA = os.environ.get('QML_PAPER_DATA', os.path.join(HERE, 'data'))
OUT = os.environ.get('QML_PAPER_TABLES', os.path.join(HERE, 'tables'))
os.makedirs(OUT, exist_ok=True)

ENC = {'medsiglip-v2': 'MedSigLIP v2', 'rad-dino': 'RAD-DINO', 'vit-b32-timm': 'ViT-B/32 (timm)'}
ENC_ORDER = ['medsiglip-v2', 'rad-dino', 'vit-b32-timm']
QS = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 16]
FACTS = []
STATUS = []          # (function, BUILT / SKIPPED / FAILED, detail)
WRITTEN = []         # table files written in this run
SOURCES = {}         # table name -> data files read for it
_READ = set()        # data files read since the last table was written
import builtins


def open(p, *a, **k):
    """builtins.open that records every read of a file in ./data (provenance of each table)."""
    mode = a[0] if a else k.get('mode', 'r')
    if isinstance(p, str) and 'r' in mode and os.path.dirname(os.path.abspath(p)) == DATA:
        _READ.add(os.path.basename(p))
    return builtins.open(p, *a, **k)


def _manifest():
    p = os.path.join(DATA, 'MANIFEST.csv')
    if not os.path.exists(p):
        return {}
    with builtins.open(p, newline='') as f:
        return {r['data_file']: r for r in csv.DictReader(f)}


MANIFEST = _manifest()
DASH = re.compile(r'(?:^|&)\s*--\s*(?=&|\\\\)', re.M)


def unnew(t):
    """Drop the \\new{...} revision markup, keep its content."""
    while True:
        i = t.find('\\new{')
        if i < 0:
            return t
        d, j = 0, i + 4
        while j < len(t):
            c = t[j]
            if c == '\\':
                j += 2
                continue
            if c == '{':
                d += 1
            elif c == '}':
                d -= 1
                if d == 0:
                    break
            j += 1
        t = t[:i] + t[i + 5:j] + t[j + 1:]


# ----------------------------------------------------------------------------- helpers
def rd(name):
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        return None
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def fl(x):
    try:
        v = float(x)
        return v if not math.isnan(v) else None
    except (TypeError, ValueError):
        return None


def xround(x, nd):
    """An exact fraction rounded to nd decimals, half away from zero, as a string. No binary floating point is involved,
    so the digits do not depend on the Python version (the built-in sum of floats is compensated from 3.12 on, which
    moved a mean that is exactly 0.5395 from 0.540 to 0.539)."""
    q = abs(x) * 10 ** nd
    n = (2 * q.numerator + q.denominator) // (2 * q.denominator)
    t = str(n).rjust(nd + 1, '0')
    return ('-' if x < 0 and n else '') + t[:-nd] + '.' + t[-nd:]


def xnum(s):
    """A printed value as an exact fraction (the first number of the cell)."""
    m = re.match(r'\s*([+-]?\d+\.?\d*(?:[eE][+-]?\d+)?)', s or '')
    return Fraction(Decimal(m.group(1))) if m else None


def xmean(xs):
    """Exact mean of printed values."""
    xs = [x for x in xs if x is not None]
    return sum(xs, Fraction(0)) / len(xs) if xs else None


def f3(x):
    if isinstance(x, Fraction):
        return xround(x, 3)
    return '--' if x is None else f'{x:.3f}'


def f2(x):
    return '--' if x is None else f'{x:.2f}'


def d3(x):
    if x is None:
        return '--'
    if isinstance(x, Fraction):
        t = xround(abs(x), 3)
        return '0.000' if t == '0.000' else ('+' if x > 0 else '$-$') + t
    if abs(x) < 0.0005:
        return '0.000'
    return ('+' if x > 0 else '$-$') + f'{abs(x):.3f}'


def pf(p):
    if p is None:
        return '--'
    if p < 0.001:
        return '$<$0.001'
    return f'{p:.3f}'


def ci(lo, hi):
    if lo is None or hi is None:
        return '--'
    def one(v):
        return ('+' if v >= 0.0005 else ('$-$' if v <= -0.0005 else '')) + f'{abs(v):.3f}'
    return f'[{one(lo)}, {one(hi)}]'


def esc(s):
    return (s.replace('\\', '\\textbackslash{}').replace('&', '\\&').replace('%', '\\%')
             .replace('_', '\\_').replace('#', '\\#'))


def status(delta, p, w=None, t=None, l=None, tol=5e-4):
    """sw strong win, w win, t tie, l loss, sl strong loss."""
    if delta is None:
        return None
    if w is not None and l is not None and w == 0 and l == 0:
        return 't'
    if abs(delta) < 1e-12:
        return 't'
    sig = p is not None and p < 0.05
    if delta > 0:
        return 'sw' if sig else 'w'
    return 'sl' if sig else 'l'


MAC = {'sw': '\\scell', 'w': '\\wcell', 't': '\\tcell', 'l': '\\lcell', 'sl': '\\slcell'}


def cell(text, st):
    return text if st is None else f'{MAC[st]}{{{text}}}'


def shade(base, frac):
    pct = int(round(max(0.0, min(1.0, frac)) * 70))
    return f'\\cellcolor{{{base}!{pct}}}'


# Layout, so that no table is shrunk to an unreadable size: text columns that wrap (table -> {column index: share of
# the line width}) and tables set sideways on a page of their own. tools/build_report.sh lists the tables that are
# still shrunk below 0.8 of their natural width.
WRAP = {'s7_followups': {0: 0.44, 1: 0.2}, 's9_gaps': {0: 0.44, 1: 0.2}, 'exactness': {0: 0.22, 2: 0.3, 4: 0.22},
        'pool_bands': {1: 0.12, 2: 0.19}, 'pooled': {0: 0.15, 1: 0.11}, 'equivalence_x4': {0: 0.3},
        'f1_age_link': {0: 0.17, 1: 0.2}, 'screens': {0: 0.24}, 'noisecal': {0: 0.3}, 'bands_r2': {0: 0.3},
        'lead_stages': {0: 0.155, 1: 0.285}}
SIDEWAYS = {'favourable_regime', 'quantum_leads_experiments', 'non_medical', 'state_vector', 'mlp_stages',
            'bands_holm', 'widegrid', 'methods', 'findings', 'uci', 'nvidia_mnist_b', 's5_scale', 's9_fairness', 'f4_echo', 'pitfall_embeddings', 'scale_v3'}
TOP_OF_PAGE = {'main_bands', 'datasets', 'findings_main', 'echo_main'}    # layout only: placed with [!tb] instead of [!htbp]


# Tables that no section of the paper or of the supplementary document inputs: computed as before (the FACT lines
# stay), not written. tab_equivalence and tab_scale are also input by no section and are still written.
NOT_WRITTEN = {'overview', 'labels_summary', 'f5_patients'}


def write(name, src, caption, label, colspec, body, legend=None, font='\\footnotesize', tcs=3,
          fit=True, stretch=1.0):
    """body: LaTeX text of the tabular content (toprule .. bottomrule)."""
    if name in NOT_WRITTEN:
        _READ.clear()
        print('not written (input by no section):', f'tab_{name}.tex')
        return
    if name in WRAP and all(ch in 'lcr' for ch in colspec):
        colspec = ''.join('>{\\raggedright\\arraybackslash}p{%s\\linewidth}' % WRAP[name][i] if i in WRAP[name] else ch for i, ch in enumerate(colspec))
    env = 'sidewaystable' if name in SIDEWAYS else 'table'
    src = [x for x in (src if isinstance(src, list) else [src]) if x]
    if any('results/2026-11_rerun_v2' in x for x in src):
        _READ.add('a_comparison.csv')                      # read once at module level
    body, caption = unnew(body), unnew(caption)
    legend = unnew(legend) if legend else legend
    # percent presentation (owner decision of 24 Nov 2026): proportions in percent, differences in percentage points,
    # through macros that keep the decimal value (percent_format.py); the data files stay in decimals
    if name in SHORT_LEGEND:
        # a sentence of the long legend that the short one keeps, computed by the generator (no number typed by hand)
        keep = SHORT_KEEP.get(name)
        kept = re.search(re.escape(keep) + r'.*?\)\.(?=\s|$)', legend or '', re.S) if keep else None
        legend = SHORT_LEGEND[name] + ((' ' + kept.group(0)) if kept else '')
    if name not in PCT_SKIP:
        body, _npct = _PF.table_body(body)
        _plog = []
        caption = _PF.convert_text(caption, name, _plog)
        legend = _PF.convert_text(legend, name, _plog) if legend else legend
        if _npct or any(x[1] != 'kept' for x in _plog):
            legend = ((legend + ' ') if legend else '') + _PF.NOTE
    if name != 'legend' and DASH.search(body) and 'dash' not in (legend or '').lower():
        legend = ((legend + ' ') if legend else '') + 'A dash marks a cell that was not run or does not apply.'
    parts = [f'% src: {x}' for x in src]
    files = sorted(_READ)
    for f in files:
        m = MANIFEST.get(f)
        if m and m.get('source'):
            parts.append(f"% data: data/{f} <- {m['source']} (commit {m['source_commit'][:10]}, md5 {m['md5']})")
        else:
            parts.append(f'% data: data/{f} (derived or not in data/MANIFEST.csv, see the note there)')
    SOURCES[name] = files
    _READ.clear()
    # Layout only: a table named in TOP_OF_PAGE goes to the top or the foot of a text page, so that it does not take a page of its own.
    parts.append('\\begin{%s}[%s]' % (env, '!tb' if name in TOP_OF_PAGE else '!htbp'))
    font = FONT_OVERRIDE.get(name, font)       # 8 pt for the two long simulator tables of Appendix C (12 pt class)
    parts.append(f'\\centering{font}')
    parts.append(f'\\caption{{{caption}}}')
    parts.append(f'\\label{{tab:{label}}}')
    parts.append(f'\\setlength{{\\tabcolsep}}{{{tcs}pt}}\\renewcommand{{\\arraystretch}}{{{stretch}}}')
    tab = f'\\begin{{tabular}}{{{colspec}}}\n{body}\n\\end{{tabular}}'
    parts.append(f'\\fit{{{tab}}}' if fit else tab)
    if legend:
        parts.append(f'\\tablelegend{{{legend}}}')
    parts.append('\\end{%s}' % env)
    with open(os.path.join(OUT, f'tab_{name}.tex'), 'w') as f:
        f.write('\n'.join(parts) + '\n')
    WRITTEN.append(f'tab_{name}.tex')
    print('wrote', f'tab_{name}.tex')


def hdr(cols):
    return ' & '.join(cols) + ' \\\\'


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


KEY5 = '\\keyall{}'

# ----------------------------------------------------------------------------- Band A / B data
comp = rd('a_comparison.csv')
C = {}
for r in comp:
    C[(r['model'], int(r['q']), r['qsvm'], r['baseline'])] = {k: (fl(v) if k not in ('model', 'qsvm', 'baseline') else v)
                                                              for k, v in r.items()}
SRC_A = 'results/2026-11_rerun_v2/ (comparison.csv, cell_means.csv; tier1_v2.tex)'


_READ.clear()


def get(m, q, a, b):
    return C.get((m, q, a, b))


# ----------------------------------------------------------------------------- Table 1: Band A
def band_a():
    rows = []
    for m in ENC_ORDER:
        for q in QS:
            r = get(m, q, 'qsvm_unbal', 'svm_linear_unbal')
            r['st'] = status(r['delta_mean'], r['p_signflip_two_sided'], r['wins'], r['ties'], r['losses'])
            rows.append((m, q, r))
    n = len(rows)
    nsig = sum(1 for _, _, r in rows if r['st'] == 'sw')
    npos = sum(1 for _, _, r in rows if r['delta_mean'] > 0)
    nties = sum(1 for _, _, r in rows if r['st'] == 't')
    nlos = sum(1 for _, _, r in rows if r['delta_mean'] < 0)
    mq = mean([r['qsvm_mean'] for _, _, r in rows])
    ml = mean([r['base_mean'] for _, _, r in rows])
    FACTS.append(f'Band A: {nsig} of {n} sig wins; positive {npos}, ties {nties}, losses {nlos}; mean F1 {mq:.4f} vs {ml:.4f}')
    best = max(rows, key=lambda x: x[2]['delta_mean'])
    L = ['\\toprule']
    L.append(f'\\multicolumn{{8}}{{c}}{{\\cellcolor{{winstrong}}\\textbf{{QSVM ahead in {nsig} of {n} cells ($p<0.05$)\\quad '
            f'positive in {npos}, tied in {nties}, behind in {nlos}}}}} \\\\')
    L.append('\\midrule')
    L.append(hdr(['\\textbf{Encoder}', '\\textbf{$q$}', '\\textbf{QSVM F1}', '\\textbf{Linear F1}',
                  '\\textbf{$\\Delta$ F1}', '\\textbf{95\\% CI}', '\\textbf{W/T/L}', '\\textbf{$p$}']))
    L.append('\\midrule')
    for m in ENC_ORDER:
        sub = [x for x in rows if x[0] == m]
        for i, (_, q, r) in enumerate(sub):
            st = r['st']
            first = f'\\multirow{{{len(sub)}}}{{*}}{{{ENC[m]}}}' if i == 0 else ''
            dtxt = d3(r['delta_mean'])
            dcell = ('\\bcell{' + dtxt + '}') if r is best[2] else cell(dtxt, st)
            L.append(' & '.join([
                first, str(q),
                f"{r['qsvm_mean']:.3f} $\\pm$ {r['qsvm_sd']:.3f}",
                f"{r['base_mean']:.3f} $\\pm$ {r['base_sd']:.3f}",
                dcell, cell(ci(r['ci_low_95'], r['ci_high_95']), st),
                cell(f"{int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])}", st),
                cell(pf(r['p_signflip_two_sided']), st)]) + ' \\\\')
        ns = sum(1 for x in sub if x[2]['st'] == 'sw')
        L.append('\\rowcolor{subtotal}\\multicolumn{2}{r}{\\emph{Mean, 11 cells}} & '
                 f"{mean([x[2]['qsvm_mean'] for x in sub]):.3f} & {mean([x[2]['base_mean'] for x in sub]):.3f} & "
                 f"{d3(mean([x[2]['delta_mean'] for x in sub]))} & "
                 f'\\multicolumn{{3}}{{c}}{{\\emph{{{ns} of 11 cells with $p<0.05$}}}} \\\\')
        L.append('\\midrule' if m != ENC_ORDER[-1] else '')
    L = [x for x in L if x != '']
    L.append('\\midrule')
    L.append(f"\\rowcolor{{gainblue}}\\multicolumn{{2}}{{r}}{{\\textbf{{Mean, {n} cells}}}} & \\textbf{{{mq:.3f}}} & \\textbf{{{ml:.3f}}} & "
             f"\\textbf{{{d3(mq - ml)}}} & \\multicolumn{{3}}{{c}}{{\\textbf{{{nsig} of {n} cells with $p<0.05$}}}} \\\\")
    L.append('\\bottomrule')
    write('bandA', [SRC_A, '(classifiers qsvm_unbal vs svm_linear_unbal; seeds 0-9; exact two-sided sign-flip p; CI 10,000-resample paired bootstrap)'],
          'Band A, untuned (the unmatched design: unweighted SVMs, $C=1$). Test F1 (positive = Private), mean $\\pm$ sd over 10 seeds; QSVM against the unweighted linear SVM on the same PCA-$q$ features.',
          'bandA', 'llccrcrr', '\n'.join(L),
          legend=KEY5 + ' Blue: largest gain. W/T/L: seeds where the QSVM is above, equal to, below the linear SVM.', stretch=1.12)


# ----------------------------------------------------------------------------- Table 2: Band B
def band_b():
    rows = []
    for m in ENC_ORDER:
        for q in QS:
            d = {'m': m, 'q': q}
            d['f1'] = {
                'q1': get(m, q, 'qsvm_bal', 'svm_linear_bal')['qsvm_mean'],
                'q25': get(m, q, 'qsvm_bal_b0.25', 'svm_linear_bal')['qsvm_mean'],
                'lin': get(m, q, 'qsvm_bal', 'svm_linear_bal')['base_mean'],
                'rbf': get(m, q, 'qsvm_bal', 'svm_rbf_bal')['base_mean'],
                'cv': get(m, q, 'qsvm_bal', 'svm_rbf_cv')['base_mean']}
            d['d'] = {}
            for bq, qn in (('qsvm_bal', 'q1'), ('qsvm_bal_b0.25', 'q25')):
                for bn, base in (('lin', 'svm_linear_bal'), ('rbf', 'svm_rbf_bal'), ('cv', 'svm_rbf_cv')):
                    r = get(m, q, bq, base)
                    d['d'][(qn, bn)] = (r['delta_mean'], r['p_signflip_two_sided'],
                                        status(r['delta_mean'], r['p_signflip_two_sided'], r['wins'], r['ties'], r['losses']))
            rows.append(d)
    keys = [('q1', 'lin'), ('q1', 'rbf'), ('q1', 'cv'), ('q25', 'lin'), ('q25', 'rbf'), ('q25', 'cv')]

    def meanrow(sub, label, shade_cmd, bold=False):
        b = (lambda s: f'\\textbf{{{s}}}') if bold else (lambda s: s)
        cells = [f'\\multicolumn{{2}}{{r}}{{{b(label)}}}']
        for k in ('q1', 'q25', 'lin', 'rbf', 'cv'):
            cells.append(b(f3(mean([x['f1'][k] for x in sub]))))
        for k in keys:
            cells.append(b(d3(mean([x['d'][k][0] for x in sub]))))
        return shade_cmd + ' & '.join(cells) + ' \\\\'

    L = ['\\toprule']
    L.append('\\multirow{2}{*}{\\textbf{Encoder}} & \\multirow{2}{*}{\\textbf{$q$}} & \\multicolumn{5}{c}{\\textbf{Mean test F1}} & '
             '\\multicolumn{3}{c}{\\textbf{QSVM $\\beta{=}1$ minus}} & \\multicolumn{3}{c}{\\textbf{QSVM $\\beta{=}\\frac14$ minus}} \\\\')
    L.append('\\cmidrule(lr){3-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-13}')
    L.append(' & & \\shortstack{QSVM\\\\$\\beta{=}1$} & \\shortstack{QSVM\\\\$\\beta{=}\\frac14$} & Linear & RBF & CV-RBF & Linear & RBF & CV-RBF & Linear & RBF & CV-RBF \\\\')
    L.append('\\midrule')
    for m in ENC_ORDER:
        sub = [x for x in rows if x['m'] == m]
        for i, x in enumerate(sub):
            first = f'\\multirow{{{len(sub)}}}{{*}}{{{ENC[m]}}}' if i == 0 else ''
            bestv = max(x['f1'].values())
            cs = [first, str(x['q'])]
            for k in ('q1', 'q25', 'lin', 'rbf', 'cv'):
                t = f3(x['f1'][k])
                cs.append(f'\\best{{{t}}}' if x['f1'][k] == bestv else t)
            for k in keys:
                dv, pv, st = x['d'][k]
                cs.append(cell(d3(dv), st))
            L.append(' & '.join(cs) + ' \\\\')
        L.append(meanrow(sub, '\\emph{Mean, 11 cells}', '\\rowcolor{subtotal}'))
        L.append('\\midrule')
    L.append(meanrow(rows, f'Mean, {len(rows)} cells', '\\rowcolor{gainblue}', bold=True))
    cnt = []
    for k in keys:
        w = sum(1 for x in rows if x['d'][k][2] == 'sw')
        l = sum(1 for x in rows if x['d'][k][2] == 'sl')
        cnt.append((w, l))
        FACTS.append(f'Band B {k}: sig wins {w}, sig losses {l}')
    L.append('\\multicolumn{7}{r}{Cells with $p<0.05$, QSVM wins / loses:} & ' +
             ' & '.join(f'{w} / {l}' for w, l in cnt) + ' \\\\')
    L.append('\\bottomrule')
    for m in ENC_ORDER:
        sub = [x for x in rows if x['m'] == m]
        FACTS.append(f'Band B {m} mean dF1 q1-lin {mean([x["d"][("q1","lin")][0] for x in sub]):+.4f}; min/max '
                     f'{min(x["d"][("q1","lin")][0] for x in sub):+.4f}/{max(x["d"][("q1","lin")][0] for x in sub):+.4f}; '
                     f'sig {sum(1 for x in sub if x["d"][("q1","lin")][2] in ("sw","sl"))}')
    FACTS.append('Band B mean F1: ' + ' '.join(f'{k}={mean([x["f1"][k] for x in rows]):.4f}' for k in ('q1', 'q25', 'lin', 'rbf', 'cv')))
    write('bandB', [SRC_A, '(classifiers qsvm_bal, qsvm_bal_b0.25 vs svm_linear_bal, svm_rbf_bal, svm_rbf_cv; seeds 0-9; exact two-sided sign-flip p)'],
          'Band B, class-weighted (same features, same class weights on both sides). Mean test F1 over 10 seeds; $\\Delta$ F1 of the balanced QSVM against each balanced classical SVM.',
          'bandB', 'llccccccccccc', '\n'.join(L),
          legend=KEY5 + ' Bold F1: best of the five in the row. CV-RBF: RBF SVM tuned by 5-fold CV on the training split.',
          font='\\footnotesize', tcs=2.5)
    return rows


# ----------------------------------------------------------------------------- Table 3: Band C
def band_c():
    r1 = rd('r1_comparison.csv')
    R = {}
    if r1:
        for r in r1:
            if r['selection'] == 'cv' and r['qsvm'] == 'qsvm_bal':
                R[(r['model'], str(r['q']), r['candset'])] = r
    mods = [('medsiglip-v2', 'medsiglip-448-v2'), ('rad-dino', 'rad-dino')]
    L = ['\\toprule']
    L.append('\\multirow{2}{*}{\\textbf{Encoder}} & \\multirow{2}{*}{\\textbf{$q$}} & \\multirow{2}{*}{\\textbf{QSVM F1}} & '
             '\\multicolumn{3}{c}{\\textbf{PCA-$q$ features}} & \\multicolumn{3}{c}{\\textbf{Full embedding}} & '
             '\\multicolumn{4}{c}{\\textbf{Pooled (strictest)}} \\\\')
    L.append('\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\\cmidrule(lr){10-13}')
    L.append(' & & & \\shortstack{Best\\\\classical} & $\\Delta$ F1 & $p$ & \\shortstack{Best\\\\classical} & $\\Delta$ F1 & $p$ & \\shortstack{Best\\\\classical} & $\\Delta$ F1 & W/T/L & $p$ \\\\')
    L.append('\\midrule')
    done = 0
    allr = []
    for mi, (mk, rk) in enumerate(mods):
        for i, q in enumerate([4, 8, 16]):
            first = f'\\multirow{{3}}{{*}}{{{ENC[mk]}}}' if i == 0 else ''
            cs = [first, str(q)]
            qv = None
            for cset in ('pca', 'full', 'pooled'):
                r = R.get((rk, str(q), cset))
                if r and qv is None:
                    qv = fl(r['qsvm_f1'])
            cs.append(f3(qv) if qv is not None else '--')
            for cset in ('pca', 'full', 'pooled'):
                r = R.get((rk, str(q), cset))
                if r:
                    done += 1
                    dv, pv = fl(r['delta_mean']), fl(r['p_signflip_two_sided'])
                    st = status(dv, pv, fl(r['wins']), fl(r['ties']), fl(r['losses']))
                    allr.append((cset, st))
                    cs += [f3(fl(r['best_classical_f1'])), cell(d3(dv), st)]
                    if cset == 'pooled':
                        cs += [cell(f"{int(float(r['wins']))}/{int(float(r['ties']))}/{int(float(r['losses']))}", st), cell(pf(pv), st)]
                    else:
                        cs += [cell(pf(pv), st)]
                else:
                    cs += ['--', '--', '--'] + (['--'] if cset == 'pooled' else [])
            L.append(' & '.join(cs) + ' \\\\')
        if mi == 0:
            L.append('\\midrule')
    L.append('\\bottomrule')
    status_txt = f'{done} of 18 (encoder, q, candidate set) cells present'
    FACTS.append('Band C: ' + status_txt)
    write('bandC', ['results/2026-11_method_best_classical/ (comparison.csv; selection = cv, qsvm = qsvm_bal)',
                    'copied to data/r1_comparison.csv when the job finishes'],
          'Band C, best tuned classical model (logistic regression, RBF SVM, random forest, gradient boosting, MLP; each CV-tuned, best chosen by CV F1 on the training split) against the balanced QSVM ($C=1$, untuned).',
          'bandC', 'llcccrccrcccr', '\n'.join(L),
          legend=KEY5 + ' Cells at $\\beta=1$ (6 of the 12 cells of the family), first run of this grid; the family-level numbers of the main text come from the refit and include $\\beta=\\frac14$. The QSVM is not tuned, the classical models are, which favours the classical side.',
          font='\\footnotesize', tcs=3)
    return R


# ----------------------------------------------------------------------------- Table 4: bands overview
def overview(brows, R):
    L = ['\\toprule']
    L.append('\\multirow{2}{*}{\\textbf{Encoder}} & \\multicolumn{4}{c}{\\textbf{Band A, untuned}} & '
             '\\multicolumn{5}{c}{\\textbf{Band B, class-weighted}} & \\multicolumn{4}{c}{\\textbf{Band C, best tuned}} \\\\')
    L.append('\\cmidrule(lr){2-5}\\cmidrule(lr){6-10}\\cmidrule(lr){11-14}')
    L.append(' & QSVM & Linear & Wins & Losses & QSVM & \\shortstack{Best\\\\classical} & Which & Wins & Losses & QSVM & \\shortstack{Best\\\\classical} & Wins & Losses \\\\')
    L.append('\\midrule')
    tot = collections.defaultdict(float)
    ncell = collections.defaultdict(int)
    allA = []
    CACC = {'cq': [], 'cb': [], 'cw': 0, 'cl': 0, 'n': 0}      # Band C summed over the encoders that have it
    for m in ENC_ORDER:
        A = [get(m, q, 'qsvm_unbal', 'svm_linear_unbal') for q in QS]
        qa, la = mean([r['qsvm_mean'] for r in A]), mean([r['base_mean'] for r in A])
        wa = sum(1 for r in A if r['delta_mean'] > 0 and r['p_signflip_two_sided'] < 0.05)
        lA = sum(1 for r in A if r['delta_mean'] < 0 and r['p_signflip_two_sided'] < 0.05)
        sub = [x for x in brows if x['m'] == m]
        bq = mean([x['f1']['q1'] for x in sub])
        cls = {k: mean([x['f1'][k] for x in sub]) for k in ('lin', 'rbf', 'cv')}
        bk = max(cls, key=cls.get)
        wb = sum(1 for x in sub for b in ('lin', 'rbf', 'cv') if x['d'][('q1', b)][2] == 'sw')
        lb = sum(1 for x in sub for b in ('lin', 'rbf', 'cv') if x['d'][('q1', b)][2] == 'sl')
        nm = {'lin': 'Linear', 'rbf': 'RBF', 'cv': 'CV-RBF'}[bk]
        # Band C
        rk = {'medsiglip-v2': 'medsiglip-448-v2', 'rad-dino': 'rad-dino'}.get(m)
        cvals = [R.get((rk, str(q), 'pooled')) for q in (4, 8, 16)] if rk else []
        cvals = [r for r in cvals if r]
        if cvals:
            cq = mean([fl(r['qsvm_f1']) for r in cvals])
            cb = mean([fl(r['best_classical_f1']) for r in cvals])
            cw = sum(1 for r in cvals if fl(r['delta_mean']) > 0 and fl(r['p_signflip_two_sided']) < 0.05)
            cl = sum(1 for r in cvals if fl(r['delta_mean']) < 0 and fl(r['p_signflip_two_sided']) < 0.05)
            ctxt = [f3(cq), f3(cb), cell(str(cw), 'sw' if cw else 't'), cell(str(cl), 'sl' if cl else 't')]
            CACC['cq'].append(cq); CACC['cb'].append(cb); CACC['cw'] += cw; CACC['cl'] += cl; CACC['n'] += len(cvals)
        else:
            ctxt = ['--'] * 4
        stA = 'sw' if wa else 't'
        L.append(' & '.join([ENC[m], f3(qa), f3(la), cell(f'{wa}/11', stA), cell(f'{lA}/11', 'sl' if lA else 't'),
                             f3(bq), f3(cls[bk]), nm, cell(f'{wb}/33', 'sw' if wb else 't'), cell(f'{lb}/33', 'sl' if lb else 't')] + ctxt) + ' \\\\')
        for k, v in (('qa', qa), ('la', la), ('wa', wa), ('lA', lA), ('bq', bq), ('wb', wb), ('lb', lb)):
            tot[k] += v
        tot['bc'] += cls[bk]
    n = len(ENC_ORDER)
    L.append('\\midrule')
    L.append('\\rowcolor{gainblue}\\textbf{All encoders} & ' + ' & '.join([
        f"\\textbf{{{tot['qa']/n:.3f}}}", f"\\textbf{{{tot['la']/n:.3f}}}",
        f"\\textbf{{{int(tot['wa'])}/33}}", f"\\textbf{{{int(tot['lA'])}/33}}",
        f"\\textbf{{{tot['bq']/n:.3f}}}", f"\\textbf{{{tot['bc']/n:.3f}}}", '',
        f"\\textbf{{{int(tot['wb'])}/99}}", f"\\textbf{{{int(tot['lb'])}/99}}"] + ([f"\\textbf{{{mean(CACC['cq']):.3f}}}", f"\\textbf{{{mean(CACC['cb']):.3f}}}", f"\\textbf{{{CACC['cw']}/{CACC['n']}}}", f"\\textbf{{{CACC['cl']}/{CACC['n']}}}"] if CACC['n'] else ['--'] * 4)) + ' \\\\')
    L.append('\\bottomrule')
    write('overview', [SRC_A, 'results/2026-11_method_best_classical/ (Band C, data/r1_comparison.csv)'],
          'The three comparison bands side by side: mean test F1 of the QSVM and of the classical comparator over each encoder\'s cells, and the number of cells with a significant win or loss ($p<0.05$).',
          'overview', 'lcccccccccccccc'[:14], '\n'.join(L),
          legend='Band A: QSVM versus the unweighted linear SVM, 11 cells per encoder. Band B: balanced QSVM ($\\beta=1$) versus the best (by mean F1) of balanced linear, balanced RBF and CV-RBF, wins and losses counted over the three comparisons (33 per encoder). '
                 'Band C: pooled CV-selected best tuned classical, $q\\in\\{4,8,16\\}$ (3 cells per encoder, two encoders; ViT was not run), wins and losses out of 6 cells in the last row. ' + KEY5,
          font='\\small', tcs=2.5, stretch=1.45)


# ----------------------------------------------------------------------------- Table 5: geometry
def geometry():
    g = rd('geo_gdiff.csv')
    cx = rd('geo_complexity.csv')
    er = rd('geo_effrank.csv')
    G = {}
    for r in g:
        if abs(float(r['lambda_rel']) - 0.01) < 1e-12 and r['model'] == 'medsiglip-448-v2':
            G[(int(r['q']), r['direction'], r['classical_kernel'])] = float(r['g_mean'])
    S = {}
    for r in cx:
        if abs(float(r['lambda_rel']) - 0.01) < 1e-12 and r['model'] == 'medsiglip-448-v2':
            S[(int(r['q']), r['kernel'])] = float(r['s_K_mean'])
    E = {}
    for r in er:
        if r['model'] == 'medsiglip-448-v2':
            E[(int(r['q']), r['kernel'])] = float(r['mean'])
    gmax = max(G[(q, 'C->Q', 'rbf_scale')] for q in QS)
    gmin = min(G[(q, 'C->Q', 'rbf_scale')] for q in QS)
    L = ['\\toprule']
    L.append('\\multirow{2}{*}{\\textbf{$q$}} & \\multicolumn{3}{c}{\\textbf{Geometric difference $g$}} & '
             '\\multicolumn{3}{c}{\\textbf{Model complexity $s$}} & \\multicolumn{3}{c}{\\textbf{Effective rank of $K$}} \\\\')
    L.append('\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}')
    L.append(' & RBF$\\to$Q & linear$\\to$Q & Q$\\to$RBF & $s_Q$ & $s_{\\mathrm{RBF}}$ & $s_{\\mathrm{lin}}$ & Quantum & RBF & Linear \\\\')
    L.append('\\midrule')
    for q in QS:
        gq = G[(q, 'C->Q', 'rbf_scale')]
        frac = (gq - 0.9) / (1.5 - 0.9)
        eq = E.get((q, 'quantum'))
        row = [str(q), shade('gainblue', frac) + f'{gq:.2f}', f"{G[(q, 'C->Q', 'linear')]:.2f}", f"{G[(q, 'Q->C', 'rbf_scale')]:.2f}",
               f"{S[(q, 'quantum')]:.2f}", f"{S[(q, 'rbf_scale')]:.2f}", f"{S[(q, 'linear')]:.2f}",
               f'{eq:.1f}' if eq else '--', f"{E[(q, 'rbf_scale')]:.1f}" if (q, 'rbf_scale') in E else '--',
               f"{E[(q, 'linear')]:.1f}" if (q, 'linear') in E else '--']
        L.append(' & '.join(row) + ' \\\\')
    L.append('\\bottomrule')
    FACTS.append(f'Geometry MedSigLIP v2 g(RBF->Q) lambda 0.01 range {gmin:.3f}-{gmax:.3f}')
    write('geometry', ['results/2026-11_kernel_geometry_v2/ (geometric_difference_summary.csv, model_complexity_summary.csv; lambda = 0.01 N, mean of 10 seeds)',
                       'results/2026-11_effrank_v2/effrank_summary.csv (q = 4, 6, 8, 11, 16 only)'],
          'Kernel geometry of the balanced QSVM against the RBF and linear kernels, MedSigLIP v2, insurance label ($g$ and $s$ at $\\lambda=0.01N$, mean of 10 seeds).',
          'geometry', 'cccccccccc'[:10], '\n'.join(L),
          legend='Blue shade: strength of $g(\\mathrm{RBF}\\to Q)$ (1.5 darkest, 0.9 none). Effective rank was computed for $q\\in\\{4,6,8,11,16\\}$ only; dash: not computed.',
          font='\\small', tcs=4, stretch=1.1)


# ----------------------------------------------------------------------------- Table 6: scale regime
def scale():
    rows = rd('scale_summary.csv')
    D = {}
    for r in rows:
        D[(r['model'], r['q_label'], r['beta_name'])] = r
    order = ['20', '32', '64', '128', '256', '512', 'full']
    L = ['\\toprule']
    L.append('\\multirow{2}{*}{\\textbf{$q$}} & \\multicolumn{4}{c}{\\textbf{Concentration of $K_Q$ ($\\beta=1$)}} & '
             '\\multicolumn{4}{c}{\\textbf{Balanced test F1 (train F1)}} \\\\')
    L.append('\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}')
    L.append(' & Off-diag. mean & Frac. $<10^{-3}$ & Eff. rank $K_Q$ & Eff. rank $K_{\\mathrm{RBF}}$ & '
             'QSVM $\\beta{=}1$ & QSVM rule & Linear & RBF \\\\')
    L.append('\\midrule')
    conc_first = {}
    for mi, (mk, nm) in enumerate((('medsiglip-448-v2', 'MedSigLIP v2'), ('rad-dino', 'RAD-DINO'))):
        L.append(f'\\multicolumn{{9}}{{l}}{{\\textbf{{{nm}}}}} \\\\')
        for q in order:
            r1 = D.get((mk, q, '1'))
            rr = D.get((mk, q, '1/sqrt(q/16)'))
            if not r1:
                continue
            fb = fl(r1['frac_below_1e-3_mean'])
            conc = fb is not None and fb > 0.5
            if conc and mk not in conc_first:
                conc_first[mk] = q
            sh = '\\cellcolor{concgold}' if conc else ''
            def ft(rw, pre):
                if not rw:
                    return '--'
                return f"{fl(rw[pre + '_test_f1_mean']):.3f} ({fl(rw[pre + '_train_f1_mean']):.3f})"
            vals = [fl(r1['qsvm_bal_test_f1_mean']), fl(rr['qsvm_bal_test_f1_mean']) if rr else None,
                    fl(r1['lin_bal_test_f1_mean']), fl(r1['rbf_bal_test_f1_mean'])]
            bst = max(v for v in vals if v is not None)
            def bf(txt, v):
                return f'\\best{{{txt}}}' if v == bst else txt
            om = fl(r1['offdiag_mean_unrounded_mean']) if 'offdiag_mean_unrounded_mean' in r1 else fl(r1['offdiag_mean_mean'])
            row = [('full' if q == 'full' else q),
                   sh + (f'{om:.4f}' if om and om >= 1e-4 else (f'{om:.1e}' if om is not None else '--')),
                   sh + f'{fb:.3f}', sh + f"{fl(r1['eff_rank_mean']):.0f}", sh + f"{fl(r1['eff_rank_rbf_mean']):.0f}",
                   bf(ft(r1, 'qsvm_bal'), vals[0]), bf(ft(rr, 'qsvm_bal'), vals[1]),
                   bf(f"{vals[2]:.3f} ({fl(r1['lin_bal_train_f1_mean']):.3f})", vals[2]),
                   bf(f"{vals[3]:.3f} ({fl(r1['rbf_bal_train_f1_mean']):.3f})", vals[3])]
            L.append(' & '.join(row) + ' \\\\')
        if mi == 0:
            L.append('\\midrule')
    L.append('\\bottomrule')
    FACTS.append(f'Scale: first q with frac<1e-3 > 0.5: {conc_first}')
    write('scale', 'results/2026-11_scale_v2/scale_summary.csv (3 seeds per cell, seeds 0-2; beta = 1 and the bandwidth rule beta = 1/sqrt(q/16))',
          'Scale regime: concentration of the fidelity kernel and balanced-SVM F1 as the number of qubits $q$ grows from 20 to the full embedding (3 seeds).',
          'scale', 'ccccccccc'[:9].replace('c', 'c'), '\n'.join(L),
          legend='Gold: concentrated regime (more than half of the off-diagonal entries below $10^{-3}$). Cells read test F1 (train F1); bold: best test F1 in the row. QSVM rule: $\\beta=1/\\sqrt{q/16}$. Eff. rank near 1896 (the training size): the Gram matrix is nearly the identity.',
          font='\\footnotesize', tcs=3)
    # colspec fix: 9 columns
    p = os.path.join(OUT, 'tab_scale.tex')
    s = open(p).read().replace('\\begin{tabular}{ccccccccc}', '\\begin{tabular}{rrrrrcccc}')
    open(p, 'w').write(s)


# ----------------------------------------------------------------------------- Table 7: nine encoders
NINE = [('medsiglip-v2', 'MedSigLIP v2'), ('rad-dino', 'RAD-DINO'), ('vit32-timm-cls', 'ViT-B/32 timm (CLS)'),
        ('vit32-in21k-cls', 'ViT-B/32 in21k (CLS)'), ('vit32-in21k-mean', 'ViT-B/32 in21k (mean)'),
        ('dinov2-base-cls', 'DINOv2-B (CLS)'), ('dinov2-base-mean', 'DINOv2-B (mean)'),
        ('biomedclip', 'BiomedCLIP'), ('xraysiglip', 'XraySigLIP')]


def encoders():
    rows = rd('enc_summary.csv')
    D = {r['set']: r for r in rows if r['q'] == '8'}
    L = ['\\toprule']
    L.append('\\multirow{2}{*}{\\textbf{Encoder}} & \\multirow{2}{*}{\\textbf{Dim}} & \\multirow{2}{*}{\\textbf{$g$(RBF$\\to$Q)}} & \\multirow{2}{*}{\\textbf{$s_Q$}} & '
             '\\multirow{2}{*}{\\textbf{$s_{\\mathrm{RBF}}$}} & \\multicolumn{3}{c}{\\textbf{Test F1}} & \\multicolumn{2}{c}{\\textbf{QSVM $-$ linear}} & \\multicolumn{2}{c}{\\textbf{QSVM $-$ RBF}} \\\\')
    L.append('\\cmidrule(lr){6-8}\\cmidrule(lr){9-10}\\cmidrule(lr){11-12}')
    L.append(' & & & & & QSVM & Linear & RBF & $\\Delta$ F1 & $p$ & $\\Delta$ F1 & $p$ \\\\')
    L.append('\\midrule')
    acc = collections.defaultdict(list)
    wl = collections.Counter()
    for k, nm in NINE:
        r = D[k]
        dl, pl = fl(r['qsvm_vs_lin_delta_mean']), fl(r['qsvm_vs_lin_p_signflip_two_sided'])
        dr, pr = fl(r['qsvm_vs_rbf_delta_mean']), fl(r['qsvm_vs_rbf_p_signflip_two_sided'])
        sl = status(dl, pl, fl(r['qsvm_vs_lin_wins']), fl(r['qsvm_vs_lin_ties']), fl(r['qsvm_vs_lin_losses']))
        sr = status(dr, pr, fl(r['qsvm_vs_rbf_wins']), fl(r['qsvm_vs_rbf_ties']), fl(r['qsvm_vs_rbf_losses']))
        wl[('lin', sl)] += 1
        wl[('rbf', sr)] += 1
        vals = [fl(r['f1_qsvm_mean']), fl(r['f1_lin_mean']), fl(r['f1_rbf_mean'])]
        b = max(vals)
        txt = [f'\\best{{{v:.3f}}}' if v == b else f'{v:.3f}' for v in vals]
        L.append(' & '.join([nm, r['dim'], f"{fl(r['g_rbf_to_q_mean']):.2f}", f"{fl(r['s_q_mean']):.1f}", f"{fl(r['s_rbf_mean']):.1f}"] + txt +
                            [cell(d3(dl), sl), cell(pf(pl), sl), cell(d3(dr), sr), cell(pf(pr), sr)]) + ' \\\\')
        for kk, v in (('g', fl(r['g_rbf_to_q_mean'])), ('sq', fl(r['s_q_mean'])), ('sr', fl(r['s_rbf_mean'])), ('fq', vals[0]),
                      ('fl', vals[1]), ('fr', vals[2]), ('dl', dl), ('dr', dr)):
            acc[kk].append(v)
    L.append('\\midrule')
    m = {k: mean(v) for k, v in acc.items()}
    L.append('\\rowcolor{gainblue}\\textbf{Mean, 9 encoders} & & ' + ' & '.join([
        f"\\textbf{{{m['g']:.2f}}}", f"\\textbf{{{m['sq']:.1f}}}", f"\\textbf{{{m['sr']:.1f}}}", f"\\textbf{{{m['fq']:.3f}}}",
        f"\\textbf{{{m['fl']:.3f}}}", f"\\textbf{{{m['fr']:.3f}}}", f"\\textbf{{{d3(m['dl'])}}}", '', f"\\textbf{{{d3(m['dr'])}}}", '']) + ' \\\\')
    L.append('\\bottomrule')
    FACTS.append(f"Nine encoders q=8: lin status {dict((k[1], v) for k, v in wl.items() if k[0]=='lin')}, rbf {dict((k[1], v) for k, v in wl.items() if k[0]=='rbf')}; g range {min(acc['g']):.2f}-{max(acc['g']):.2f}")
    write('encoders', 'results/2026-11_extract/summary.csv (rows with q = 8; seeds 0-9; g and s at lambda = 0.01 N; exact two-sided sign-flip p)',
          'Nine image encoders at $q=8$, insurance label: kernel geometry and balanced test F1 (mean of 10 seeds) of the QSVM, linear and RBF SVMs.',
          'encoders', 'lrrrrccccrcr', '\n'.join(L),
          legend=KEY5 + ' Bold F1: best of the three. MedSigLIP v2, RAD-DINO and ViT-B/32 timm are the three Band A to C encoders; the other six were re-extracted on 31 Oct 2026.')


# ----------------------------------------------------------------------------- Table 8: labels
def labels():
    gl = rd('g_labels_comparison.csv')
    g2 = rd('g2_comparison.csv')
    n3 = rd('n3_comparison.csv')

    def pick(rows, model, q, label, qs, base, mk):
        for r in rows:
            if r['model'] == model and r['q'] == str(q) and r['label'] == label and r.get('qsvm', 'qsvm_bal') == qs and r['baseline'] == base:
                return r
        return None

    out = []   # (group, label, enc, n, qsvm, lin, rbf, dl, pl, sl, dr, pr, sr)
    summ = collections.defaultdict(lambda: collections.defaultdict(list))

    def add(group, label, enc, n, rl, rr, f1l, f1q, f1r, dl, pl, wl, dr, pr, wr, q, lab_all):
        sl = status(dl, pl, *wl)
        sr = status(dr, pr, *wr)
        summ[group]['lin'].append((dl, sl))
        summ[group]['rbf'].append((dr, sr))
        if q == 8:
            out.append((group, label, enc, n, f1q, f1l, f1r, dl, pl, sl, dr, pr, sr))

    # insurance (Band B data)
    for m, en in (('medsiglip-v2', 'MedSigLIP'), ('rad-dino', 'RAD-DINO')):
        for q in QS:
            a = get(m, q, 'qsvm_bal', 'svm_linear_bal')
            b = get(m, q, 'qsvm_bal', 'svm_rbf_bal')
            add('Insurance', 'Insurance (Private)', en, 10, None, None, a['base_mean'], a['qsvm_mean'], b['base_mean'],
                a['delta_mean'], a['p_signflip_two_sided'], (a['wins'], a['ties'], a['losses']),
                b['delta_mean'], b['p_signflip_two_sided'], (b['wins'], b['ties'], b['losses']), q, None)
    # three-encoder summary for insurance: all 33 cells
    for q in QS:
        a = get('vit-b32-timm', q, 'qsvm_bal', 'svm_linear_bal')
        b = get('vit-b32-timm', q, 'qsvm_bal', 'svm_rbf_bal')
        summ['Insurance']['lin'].append((a['delta_mean'], status(a['delta_mean'], a['p_signflip_two_sided'], a['wins'], a['ties'], a['losses'])))
        summ['Insurance']['rbf'].append((b['delta_mean'], status(b['delta_mean'], b['p_signflip_two_sided'], b['wins'], b['ties'], b['losses'])))
    # G labels
    names = {'sex_F': 'Sex (F)', 'age_ge65': 'Age $\\geq$ 65', 'view_PA': 'View (PA)', 'race_nonwhite': 'Race (non-white)', 'mortality': 'Mortality'}
    for lab in ['sex_F', 'age_ge65', 'view_PA', 'race_nonwhite', 'mortality']:
        for model, en in (('medsiglip-448', 'MedSigLIP$^\\dagger$'), ('rad-dino', 'RAD-DINO')):
            for q in (4, 8, 16):
                a = pick(gl, model, q, lab, 'qsvm_bal', 'linear_bal', None) if False else None
                a = next(r for r in gl if r['model'] == model and r['q'] == str(q) and r['label'] == lab and r['baseline'] == 'linear_bal')
                b = next(r for r in gl if r['model'] == model and r['q'] == str(q) and r['label'] == lab and r['baseline'] == 'rbf_bal')
                add('Metadata and outcome', names[lab], en, int(a['n_seeds']), None, None, fl(a['base_f1_mean']), fl(a['qsvm_bal_f1_mean']),
                    fl(b['base_f1_mean']), fl(a['delta_f1_mean']), fl(a['p_signflip_two_sided']),
                    (fl(a['qsvm_bal_wins']), fl(a['ties']), fl(a['qsvm_bal_losses'])),
                    fl(b['delta_f1_mean']), fl(b['p_signflip_two_sided']),
                    (fl(b['qsvm_bal_wins']), fl(b['ties']), fl(b['qsvm_bal_losses'])), q, None)
    # G2 and N3
    def run(rows, group, labs, nm):
        for lab in labs:
            for model, en in (('medsiglip-448-v2', 'MedSigLIP'), ('rad-dino', 'RAD-DINO'), ('xraysiglip', 'XraySigLIP')):
                for q in (4, 8, 16):
                    a = next(r for r in rows if r['model'] == model and r['q'] == str(q) and r['label'] == lab and r['qsvm'] == 'qsvm_bal' and r['baseline'] == 'svm_linear_bal')
                    b = next(r for r in rows if r['model'] == model and r['q'] == str(q) and r['label'] == lab and r['qsvm'] == 'qsvm_bal' and r['baseline'] == 'svm_rbf_bal')
                    add(group, nm.get(lab, lab), en, int(a['n_seeds']), None, None, fl(a['base_mean']), fl(a['qsvm_mean']), fl(b['base_mean']),
                        fl(a['delta_mean']), fl(a['p_signflip_two_sided']), (fl(a['wins']), fl(a['ties']), fl(a['losses'])),
                        fl(b['delta_mean']), fl(b['p_signflip_two_sided']), (fl(b['wins']), fl(b['ties']), fl(b['losses'])), q, None)
    g2labs = ['Atelectasis', 'Cardiomegaly', 'Lung Opacity', 'No Finding', 'Pleural Effusion', 'Support Devices']
    run(g2, 'CheXpert findings', g2labs, {})
    run(n3, 'Composites', ['C2', 'C3', 'C6'], {'C2': 'C2: Edema or Effusion', 'C3': 'C3: Atelect. xor Effusion', 'C6': 'C6: Opacity xor Cardiomeg.'})

    groups = ['Insurance', 'Metadata and outcome', 'CheXpert findings', 'Composites']
    L = ['\\toprule']
    L.append('\\multirow{2}{*}{\\textbf{Label}} & \\multirow{2}{*}{\\textbf{Encoder}} & \\multirow{2}{*}{\\textbf{Seeds}} & \\multicolumn{3}{c}{\\textbf{Test F1}} & '
             '\\multicolumn{2}{c}{\\textbf{QSVM $-$ linear}} & \\multicolumn{2}{c}{\\textbf{QSVM $-$ RBF}} \\\\')
    L.append('\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}')
    L.append(' & & & QSVM & Linear & RBF & $\\Delta$ F1 & $p$ & $\\Delta$ F1 & $p$ \\\\')
    L.append('\\midrule')
    for gi, g in enumerate(groups):
        sub = [x for x in out if x[0] == g]
        L.append(f'\\rowcolor{{subtotal}}\\multicolumn{{10}}{{l}}{{\\textbf{{{g}}}}} \\\\')
        last = None
        labs = [x[1] for x in sub]
        for x in sub:
            _, lab, en, n, fq, fln, fr, dl, pl, sl, dr, pr, sr = x
            first = lab if lab != last else ''
            last = lab
            vals = [fq, fln, fr]
            b = max(vals)
            txt = [f'\\best{{{v:.3f}}}' if v == b else f'{v:.3f}' for v in vals]
            L.append(' & '.join([first, en, str(n)] + txt + [cell(d3(dl), sl), cell(pf(pl), sl), cell(d3(dr), sr), cell(pf(pr), sr)]) + ' \\\\')
    L.append('\\bottomrule')
    write('labels', ['results/2026-11_rerun_v2/comparison.csv (insurance, qsvm_bal)',
                     'results/2026-11_tier3_labels/labels_comparison.csv (sex, age, view, race, mortality; 5 seeds; MedSigLIP v1 folder)',
                     'results/2026-11_method_chexpert_labels/comparison.csv (CheXpert findings, 10 seeds)',
                     'results/2026-11_method_comorbidity_labels/comparison.csv (composites C2, C3, C6, 10 seeds)'],
          'Other labels at $q=8$: balanced QSVM against the balanced linear and RBF SVMs, mean test F1 over seeds and the paired difference.',
          'labels', 'llcccccrcr', '\n'.join(L),
          legend=KEY5 + ' $^\\dagger$ saved MedSigLIP folder (not v2), 5 seeds, so the smallest attainable two-sided $p$ is 0.0625. Bold F1: best of the three. Untestable composites C1, C4, C5 (fewer than 40 test positives) are omitted.',
          font='\\scriptsize', tcs=3, stretch=0.95)

    # summary over q and encoders
    L = ['\\toprule']
    L.append('\\multirow{2}{*}{\\textbf{Label group}} & \\multirow{2}{*}{\\textbf{Cells}} & \\multicolumn{3}{c}{\\textbf{QSVM versus linear}} & \\multicolumn{3}{c}{\\textbf{QSVM versus RBF}} \\\\')
    L.append('\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}')
    L.append(' & & Mean $\\Delta$ F1 & Wins & Losses & Mean $\\Delta$ F1 & Wins & Losses \\\\')
    L.append('\\midrule')
    tw = tl = 0
    for g in groups:
        lin, rbf = summ[g]['lin'], summ[g]['rbf']
        cs = [esc(g), str(len(lin))]
        for lst in (lin, rbf):
            w = sum(1 for d, s in lst if s == 'sw')
            l = sum(1 for d, s in lst if s == 'sl')
            cs += [d3(mean([d for d, s in lst])), cell(str(w), 'sw' if w else 't'), cell(str(l), 'sl' if l else 't')]
            FACTS.append(f'Labels {g} {len(lst)} cells: sig wins {w}, sig losses {l}, mean d {mean([d for d, s in lst]):+.4f}')
        L.append(' & '.join(cs) + ' \\\\')
    L.append('\\bottomrule')
    write('labels_summary', ['same four sources as tab_labels.tex, all q in the grids (insurance 11 q, others q = 4, 8, 16) and all encoders'],
          'Label scan summary: cells (label, encoder, $q$) where the balanced QSVM is significantly above (wins) or below (losses) the balanced classical SVM, $p<0.05$.',
          'labels_summary', 'lrrrrrrr', '\n'.join(L),
          legend=KEY5 + ' Counts of cells; green when at least one win, red when at least one loss, no shading when none.', font='\\small', tcs=4, stretch=1.1)


# ----------------------------------------------------------------------------- Table 9: methods
def parse_md(path):
    secs = collections.OrderedDict()
    cur = None
    hdr_ = None
    for line in open(path):
        line = line.rstrip('\n')
        if line.startswith('#'):
            cur = line.lstrip('#').strip()
            secs.setdefault(cur, [])
            hdr_ = None
            continue
        if line.startswith('|'):
            cells = [c.strip() for c in line.strip().strip('|').split('|')]
            if all(re.fullmatch(r':?-+:?', c) for c in cells if c):
                continue
            if hdr_ is None:
                hdr_ = cells
            else:
                if cur is not None and len(cells) == len(hdr_):
                    secs[cur].append(dict(zip(hdr_, cells)))
        else:
            if line.strip() == '':
                hdr_ = None if hdr_ is not None else hdr_
    return secs


def num(s):
    m = re.match(r'\s*([+-]?\d+\.?\d*(?:[eE][+-]?\d+)?)', s or '')
    return float(m.group(1)) if m else None


def methods():
    rows = []   # (id, name, cells, mf1, lin, rbf, q1, nw, nl, verdict-status, verdict text)

    # Means of printed values are exact fractions (xnum, xmean) and are rounded once, half away from zero (xround).
    TEN = lambda d: Fraction(1, 100) if isinstance(d, Fraction) else 0.01    # the threshold of 0.01, exact where the difference is

    def verdict(mf, lin, rbf, nw, nl):
        best = max(v for v in (lin, rbf) if v is not None)
        d = mf - best
        if nw > 0 and d > TEN(d):
            return 'sw', 'beats baselines'
        if d < -TEN(d):
            return 'l', 'below baselines'
        return 't', 'tie'

    # S1
    s1 = parse_md(os.path.join(DATA, 's1_summary.md'))
    mc = {r['classifier']: num(r['F1']) for r in s1['Mean over cells']}
    pt = next(v for k, v in s1.items() if k.startswith('Paired tests'))
    tw = sum(1 for r in pt if num(r['dF1']) > 0 and num(r['p']) < 0.05)
    tl = sum(1 for r in pt if num(r['dF1']) < 0 and num(r['p']) < 0.05)
    nt = len(pt)
    st, tx = verdict(mc['qsvm_trained'], mc['svm_linear_bal'], mc['svm_rbf_cv'], 0 if tw == 0 else tw, tl)
    rows.append(('S1', 'Trained kernel (alignment)', 8, mc['qsvm_trained'], mc['svm_linear_bal'], mc['svm_rbf_cv'],
                 mc['qsvm_untrained_b1_mine'], tw, tl, nt, st, tx, 'results/2026-11_method_trained_kernel/summary.md'))
    # S2
    s2 = parse_md(os.path.join(DATA, 's2_summary.md'))
    allc = next(v for k, v in s2.items() if k.startswith('Mean over all cells'))[0]
    dif = next(v for k, v in s2.items() if k.startswith('Cells where a rule'))
    for rule, nm in (('rule_A', 'Selected kernel, rule A'), ('rule_B', 'Selected kernel, rule B'), ('rule_C', 'Selected kernel, rule C')):
        w = sum(1 for r in dif if r['method'] == rule and r['baseline'] in ('linear_bal', 'rbf_cv_bal', 'qsvm_bal_beta1') and num(r['delta']) > 0)
        l = sum(1 for r in dif if r['method'] == rule and r['baseline'] in ('linear_bal', 'rbf_cv_bal', 'qsvm_bal_beta1') and num(r['delta']) < 0)
        mf = num(allc[rule])
        st, tx = verdict(mf, num(allc['linear_bal']), num(allc['rbf_cv_bal']), w, l)
        rows.append(('S2', nm, 10, mf, num(allc['linear_bal']), num(allc['rbf_cv_bal']), num(allc['qsvm_bal_beta1']), w, l, 30, st, tx,
                     'results/2026-11_method_geometry_guided/summary.md'))
    # N1 dead ends
    n1 = parse_md(os.path.join(DATA, 'n1_summary.md'))
    ref = {(r['model'], r['q']): xnum(r['f1_mean']) for r in n1['ref']}
    for sec, nm in (('#8', 'Angle scale $\\beta$'), ('#12', 'Repeated blocks'), ('#13', 'Projected kernel'),
                    ('#16', 'Three-DOF map'), ('N1-dense', 'Dense encoding')):
        by = collections.defaultdict(list)
        for r in n1[sec]:
            by[r['variant']].append(r)
        stats_ = {v: xmean([xnum(r['f1_mean']) for r in rs]) for v, rs in by.items()}
        bv = max(stats_, key=stats_.get)
        rs = by[bv]
        lin = xmean([xnum(r['f1_linear_same_feat']) for r in rs])
        rbf = xmean([xnum(r['f1_rbf_same_feat']) for r in rs])
        q1 = xmean([ref[(r['model'], r['q'])] for r in rs])
        allrs = n1[sec]
        w = sum(1 for r in allrs if num(r['p_flip_lin']) < 0.05) + sum(1 for r in allrs if num(r['p_flip_rbf']) < 0.05)
        l = sum(1 for r in allrs if num(r['p_flip_lin']) > 0.95) + sum(1 for r in allrs if num(r['p_flip_rbf']) > 0.95)
        st, tx = verdict(stats_[bv], lin, rbf, w, 0)
        if sec == '#13' and st == 't':
            tx = 'tie (Bloch-vector variant)'
        rows.append(('N1', nm, len(rs), stats_[bv], lin, rbf, q1, w, l, 2 * len(allrs), st, tx,
                     'results/2026-11_method_reopen_dead_ends/summary.md'))
    # N2 stacking
    n2 = parse_md(os.path.join(DATA, 'n2_summary.md'))
    tab = n2['Mean test F1 (AUC) per cell: base models and stacks']
    mm = lambda col: xmean([xnum(r[col]) for r in tab])
    ctr = n2['test_f1']
    for sc, nm in (('stack_q1', 'Stack + QSVM $\\beta=1$'), ('stack_q025', 'Stack + QSVM $\\beta=\\frac14$'), ('stack_rbf4', 'Stack + RBF $\\times4$')):
        sub = [r for r in ctr if r['stack vs stack_cl'] == sc]
        w = sum(1 for r in sub if num(r['delta [95% CI]']) > 0 and num(r['p']) < 0.05)
        l = sum(1 for r in sub if num(r['delta [95% CI]']) < 0 and num(r['p']) < 0.05)
        base = mm('stack_cl')
        mf = mm(sc)
        st, tx = verdict(mf, mm('svm_linear'), mm('svm_rbf'), w, l)
        # stacking is compared with the classical-only stack
        d = mf - base
        st, tx = ('sw', 'beats stack') if d > TEN(d) else (('l', 'below stack') if d < -TEN(d) else ('t', 'tie (vs stack)'))
        rows.append(('N2', nm, 8, mf, mm('svm_linear'), mm('svm_rbf'), mm('qsvm_b1'), w, l, len(sub), st, tx,
                     'results/2026-11_method_stacking_diversity/summary.md'))
    # N4 subgroups
    n4 = parse_md(os.path.join(DATA, 'n4_summary.md'))
    tab4 = next(v for k, v in n4.items() if k.startswith('Mean subgroup metrics'))
    def ov(model):
        return xmean([xnum(r['overall F1']) for r in tab4 if r['model'] == model])
    rows.append(('N4', 'Subgroup behaviour (worst-group AUC gap)', 6, ov('qsvm_b1'), ov('linear'), ov('rbf'), ov('qsvm_b1'), 0, 0, 12, 't',
                 '0 of 12 cells', 'results/2026-11_method_subgroup_behaviour/summary.md'))

    GROUPN = {'S1': 'Trained', 'S2': 'Selected', 'N1': 'Reopened', 'N2': 'Stacking', 'N4': 'Subgroups'}
    # the QSVM column header names beta, which keeps table_body() off that column: convert its proportions here
    q1pc = lambda s: s if s == '--' else '\\pcn{%s}{%s}' % (s, _PF.shift(s))
    L = ['\\toprule']
    L.append('\\multirow{2}{*}{\\textbf{Group}} & \\multirow{2}{*}{\\textbf{Method (variant)}} & \\multirow{2}{*}{\\textbf{Cells}} & \\multicolumn{4}{c}{\\textbf{Mean test F1}} & '
             '\\multirow{2}{*}{\\textbf{\\shortstack{$\\Delta$ vs\\\\best}}} & \\multicolumn{3}{c}{\\textbf{Tests at $p<0.05$}} & \\multirow{2}{*}{\\textbf{Result}} \\\\')
    L.append('\\cmidrule(lr){4-7}\\cmidrule(lr){9-11}')
    L.append(' & & & Method & Linear & RBF & \\shortstack{QSVM\\\\$\\beta{=}1$} & & Wins & Losses & Of & \\\\')
    L.append('\\midrule')
    prev = None
    for (i, nm, nc, mf, lin, rbf, q1, w, l, nt, st, tx, src) in rows:
        if prev and prev != i:
            L.append('\\midrule')
        first_of_group = (prev != i)
        prev = i
        best = max(v for v in (lin, rbf) if v is not None)
        d = mf - best
        L.append(' & '.join([GROUPN[i] if first_of_group else '', nm, str(nc), f3(mf), f3(lin), f3(rbf), q1pc(f3(q1)), cell(d3(d), st), cell(str(w), st), cell(str(l), st), cell(str(nt), st), cell(tx, st)]) + ' \\\\')
        f4 = lambda v: xround(v, 4) if isinstance(v, Fraction) else f'{v:.4f}'
        FACTS.append(f'Method {i} {nm}: F1 {f4(mf)} lin {f4(lin)} rbf {f4(rbf)} q1 {f4(q1)} sigW {w} sigL {l} of {nt} -> {tx}')
    L.append('\\bottomrule')
    write('methods', ['results/2026-11_method_trained_kernel/summary.md',
                      'results/2026-11_method_geometry_guided/summary.md',
                      'results/2026-11_method_reopen_dead_ends/summary.md',
                      'results/2026-11_method_stacking_diversity/summary.md',
                      'results/2026-11_method_subgroup_behaviour/summary.md'],
          'Methods tested to improve on the fixed balanced QSVM: mean test F1 over the cells each method ran on, against the same-cell classical baselines.',
          'methods', 'llccccccccrl', '\n'.join(L),
          legend='Groups: trained kernel, geometry-selected kernel, reopened variants, stacking, subgroup behaviour. Linear and RBF: balanced SVMs on the same features (cross-validated RBF for the trained and the selected kernel). '
                 'Tests: paired tests at $p<0.05$ against those baselines (reopened variants: one-sided, all variants, same-feature linear and RBF; stacking: against the classical stack; subgroups: cells set in the protocol). The rows of the reopened variants show the variant with the best mean F1. '
                 'For the projected kernel the row is the Bloch-vector variant, while 125 of the 128 losses belong to the variants built from Z expectations alone, which are below both baselines. '
                 '\\tieswatch{}\\,no gain over the baselines\\quad \\colorbox{lossred}{\\strut\\ \\ }\\,below the baselines.',
          font='\\footnotesize', tcs=2.5, stretch=1.15)


# ----------------------------------------------------------------------------- Table 10: pitfalls
def pitfalls():
    cm = rd('a_cell_means.csv')
    D = {(r['model'], int(r['q']), r['classifier']): r for r in cm}
    m = 'medsiglip-v2'
    L = ['\\toprule']
    L.append('\\multirow{2}{*}{\\textbf{$q$}} & \\multicolumn{4}{c}{\\textbf{Unweighted SVC}} & \\multicolumn{4}{c}{\\textbf{Class-weighted SVC}} \\\\')
    L.append('\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}')
    L.append(' & \\multicolumn{2}{c}{Training-only scaling} & \\multicolumn{2}{c}{Matched scaling} & \\multicolumn{2}{c}{Training-only scaling} & \\multicolumn{2}{c}{Matched scaling} \\\\')
    L.append('\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}')
    L.append(' & Test F1 & Train F1 & Test F1 & Train F1 & Test F1 & Train F1 & Test F1 & Train F1 \\\\')
    L.append('\\midrule')
    nzero = 0
    for q in QS:
        pu, cu = D[(m, q, 'qsvm_paper_unbal')], D[(m, q, 'qsvm_unbal')]
        pb, cb = D[(m, q, 'qsvm_paper_bal')], D[(m, q, 'qsvm_bal')]
        def tr(r):
            v = fl(r['train_f1_mean'])
            if v is not None and round(v, 3) == 0.0:
                return '\\slcell{0.000}'
            return f3(v)
        nzero += sum(1 for r in (pu, pb) if round(fl(r['train_f1_mean']), 3) == 0.0)
        L.append(' & '.join([str(q), f3(fl(pu['f1_mean'])), tr(pu), f3(fl(cu['f1_mean'])), tr(cu),
                             f3(fl(pb['f1_mean'])), tr(pb), f3(fl(cb['f1_mean'])), tr(cb)]) + ' \\\\')
    L.append('\\midrule')
    def mn(cl, k):
        return mean([fl(D[(m, q, cl)][k]) for q in QS])
    L.append('\\rowcolor{gainblue}\\textbf{Mean} & ' + ' & '.join(f'\\textbf{{{mn(c, k):.3f}}}' for c, k in (
        ('qsvm_paper_unbal', 'f1_mean'), ('qsvm_paper_unbal', 'train_f1_mean'), ('qsvm_unbal', 'f1_mean'), ('qsvm_unbal', 'train_f1_mean'),
        ('qsvm_paper_bal', 'f1_mean'), ('qsvm_paper_bal', 'train_f1_mean'), ('qsvm_bal', 'f1_mean'), ('qsvm_bal', 'train_f1_mean'))) + ' \\\\')
    L.append('\\bottomrule')
    FACTS.append(f'Pitfall scaling: train F1 = 0.000 cells (saved path): {nzero}')
    write('pitfall_scaling', 'results/2026-11_rerun_v2/cell_means.csv (MedSigLIP v2; qsvm_paper_* = saved trace-normalised train kernel with raw test kernel, qsvm_* = both raw; 10 seeds)',
          'Pitfall 1, kernel scaling: the original scaling path (train Gram divided by its trace, test block raw) against the corrected raw kernels, MedSigLIP v2, mean over 10 seeds.',
          'pitfall_scaling', 'rcccccccc', '\n'.join(L),
          legend='Red: training F1 = 0.000 with positive test F1, the signature of mismatched train and test kernel scales. ' + 'Corrected = both Grams raw (unit diagonal).',
          font='\\small', tcs=4, stretch=1.05)

    # embeddings provenance
    st = rd('g_seed_file_stats.csv')
    r9 = [x for x in st if x['data_type'] == '9']
    L = ['\\toprule']
    L.append('\\textbf{Encoder} & \\textbf{Seeds} & \\textbf{Checkpoint} & \\textbf{Columns} & \\textbf{Mean $\\ell_2$ norm} & \\textbf{Per-dim sd} & \\textbf{PC1 variance} & \\textbf{Same-image cosine} \\\\')
    L.append('\\midrule')
    info = {'medsiglip-448': ('MedSigLIP (stored folder)', ('\\texttt{medsiglip-448}', '\\texttt{siglip-so400m-patch14-384}'), ('0.145 (min 0.065)', '1.000')),
            'rad-dino': ('RAD-DINO', ('\\texttt{rad-dino}', '\\texttt{rad-dino}'), ('1.000 (max diff 0.028)', '1.000')),
            'vit-base-patch32-224': ('ViT-B/32', ('\\texttt{vit-base-patch32-224}', '\\texttt{vit-base-patch32-224}'), ('1.000 (max diff 0.046)', '1.000'))}
    for e, (nm, ck, cs_) in info.items():
        s0 = next(x for x in r9 if x['encoder'] == e and x['seed'] == '0')
        o = [x for x in r9 if x['encoder'] == e and x['seed'] != '0']
        mo = lambda k: mean([fl(x[k]) for x in o])
        bad = e == 'medsiglip-448'
        l0 = f"{fl(s0['l2_mean']):.2f}"
        l1 = f"{mo('l2_mean'):.2f}"
        row0 = [f'\\multirow{{2}}{{*}}{{{nm}}}', '0', ck[0], s0['cols'], l0, f"{fl(s0['dim_std_mean']):.3f}", f"{100*fl(s0['evr_pc1']):.1f}\\%", cs_[0]]
        row1 = ['', '1 to 19', ck[1], o[0]['cols'], l1, f"{mo('dim_std_mean'):.3f}", f"{100*mo('evr_pc1'):.1f}\\%", cs_[1]]
        if bad:
            row0 = [row0[0]] + [f'\\slcell{{{c}}}' if c not in ('',) else c for c in row0[1:]]
        L.append(' & '.join(row0) + ' \\\\')
        L.append(' & '.join(row1) + ' \\\\')
        L.append('\\midrule' if e != 'vit-base-patch32-224' else '\\bottomrule')
    write('pitfall_embeddings', ['results/2026-11_audit/G_embeddings_provenance/ (seed_file_stats.csv, data type 9; README.md findings 1 and H re-extraction)'],
          'Pitfall 2, embedding provenance: seed 0 against seeds 1 to 19 of each saved encoder (saved files).',
          'pitfall_embeddings', 'llllrrrl', '\n'.join(L),
          legend='Red: MedSigLIP seed 0 is a different extraction (\\texttt{google/medsiglip-448}) from seeds 1 to 19 (\\texttt{google/siglip-so400m-patch14-384}); columns in the seed files differ because labels were patched later. '
                 'Seeds 1 to 19 mean for the norm, sd and PC1 columns. Cosine: same image, seed 0 against seeds 1 to 9 (seed-0 rows) and among seeds 1 to 9 (other rows). Aggregates only.',
          font='\\footnotesize', tcs=3, stretch=1.1)


# ----------------------------------------------------------------------------- Table 11: noise and cutn
def noise():
    L = ['\\toprule']
    L.append('\\multirow{2}{*}{\\textbf{$q$}} & \\multicolumn{5}{c}{\\textbf{Mean test F1, 3 seeds, 400 training rows}} & \\multicolumn{2}{c}{\\textbf{Kernel change}} \\\\')
    L.append('\\cmidrule(lr){2-6}\\cmidrule(lr){7-8}')
    L.append(' & Exact & 4096 shots & Noisy (Aer) & Linear & RBF & Shots only & Noisy \\\\')
    L.append('\\midrule')
    rowsn = [(4, 0.484, 0.506, 0.484, 0.499, 0.489, 0.0051, 0.0526), (6, 0.500, 0.501, 0.501, 0.510, 0.504, 0.0050, 0.0636)]
    for q, ex, sh, no, li, rb, k1, k2 in rowsn:
        L.append(f'{q} & {ex:.3f} & {sh:.3f} & {no:.3f} & {li:.3f} & {rb:.3f} & {k1:.4f} & {k2:.4f} \\\\')
    L.append('\\bottomrule')
    write('noise', 'results/2026-11_noise_v2/README.md (Headline table; noise_comparison.csv, noise_kernels_stats.csv). Depolarizing p1 = 0.001, p2 = 0.01, readout 0.02, MedSigLIP v2',
          'Noise model: exact, 4096-shot and noisy (Aer density matrix) QSVM test F1 against the balanced linear and RBF SVMs, MedSigLIP v2; kernel change is the mean absolute difference on the train Gram against the exact kernel.',
          'noise', 'ccccccrr', '\n'.join(L),
          legend='No collapse in any run. With 3 seeds the F1 differences are small against the seed-to-seed spread, and no significance test was run.',
          font='\\small', tcs=4, stretch=1.1)

    xc = open(os.path.join(DATA, 'xcheck_README.md')).read()
    sec = xc.split('### Per (encoder, q, beta), over seeds 0-2')[1]
    tl = []
    for l in sec.splitlines():
        if l.startswith('|') and not l.startswith('|---') and 'encoder' not in l.split('|')[1]:
            tl.append(l)
        elif tl and not l.startswith('|'):
            break
    L = ['\\toprule']
    L.append('\\multirow{2}{*}{\\textbf{Encoder}} & \\multirow{2}{*}{\\textbf{$q$}} & \\multirow{2}{*}{\\textbf{$\\beta$}} & \\multirow{2}{*}{\\textbf{Tasks}} & '
             '\\multicolumn{2}{c}{\\textbf{Train kernel}} & \\multicolumn{2}{c}{\\textbf{Test kernel}} & '
             '\\multirow{2}{*}{\\textbf{\\shortstack{Max diff,\\\\same features}}} & \\multirow{2}{*}{\\textbf{Max $|\\Delta$F1|}} \\\\')
    L.append('\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}')
    L.append(' & & & & Max diff & Mean diff & Max diff & Mean diff & & \\\\')
    L.append('\\midrule')
    prev = None
    nok = 0
    for l in tl:
        c = [x.strip() for x in l.strip().strip('|').split('|')]
        enc, q, beta, tasks, trmax, trmean, temax, temean, ident, f1d, lab = c
        encn = {'medsiglip-448': 'MedSigLIP', 'rad-dino': 'RAD-DINO'}[enc]
        beta_tx = {'1': '1', '1/4': '$\\frac14$'}[beta]
        sc = lambda s: s.replace('e-0', '\\!\\times\\!10^{-').replace('e+0', '\\!\\times\\!10^{') if False else s
        def sci(s):
            if s in ('n/a', ''):
                return '--'
            m, e = s.split('e')
            return f'${m}\\!\\times\\!10^{{{int(e)}}}$'
        ok = ident != 'n/a' and float(ident.replace('e', 'E')) < 1e-3
        st = 'sw' if ok else ('t' if ident == 'n/a' else 'l')
        if ident == 'n/a':
            pass
        first = encn if encn != prev else ''
        if prev and encn != prev:
            L.append('\\midrule')
        prev = encn
        f1c = 't' if float(f1d) == 0.0 else ('l' if float(f1d) >= 0.02 else None)
        L.append(' & '.join([first, q, beta_tx, tasks, sci(trmax), sci(trmean), sci(temax), sci(temean), cell(sci(ident), 'sw' if ok else None), cell(f1d, f1c)]) + ' \\\\')
        nok += 1 if ok else 0
    L.append('\\bottomrule')
    FACTS.append(f'Crosscheck rows {len(tl)}, identical-feature blocks agreeing <1e-3: {nok}')
    write('crosscheck', 'results/2026-11_scale_gpu/crosscheck_mps/README.md (per (encoder, q, beta) table; crosscheck.csv, timing.csv; all 60 tasks, 2026-11-02 17:15; commit 372c185a on exp/baselines-2026-11)',
          'cuTensorNet kernels against the exact MPS kernel: absolute differences by encoder, $q$ and $\\beta$ (seeds 0 to 2), all 60 GPU tasks.',
          'crosscheck', 'llcccccccc'[:10].replace('c', 'c'), '\n'.join(L),
          legend='Every block was computed from identical, seeded-PCA features, so every difference is a kernel difference; green: below $10^{-3}$. The MedSigLIP rows read the original embedding files (the legacy mixed files). '
                 '\\tieswatch{}\\,no F1 change in any task.',
          font='\\scriptsize', tcs=3, stretch=1.06)


# ----------------------------------------------------------------------------- legend
def legend():
    L = ['\\toprule']
    L.append('\\textbf{Colour} & \\textbf{Meaning} \\\\')
    L.append('\\midrule')
    L.append('\\scell{\\phantom{00}} & QSVM above the classical comparator, $p<0.05$ (exact sign-flip test) \\\\')
    L.append('\\wcell{\\phantom{00}} & QSVM above the comparator, not significant \\\\')
    L.append('\\tcell{\\phantom{00}} & Tie (identical F1 in every seed) \\\\')
    L.append('\\lcell{\\phantom{00}} & QSVM below the comparator, not significant \\\\')
    L.append('\\slcell{\\phantom{00}} & QSVM below the comparator, $p<0.05$ (also: training F1 = 0.000, different extraction) \\\\')
    L.append('\\bcell{\\phantom{00}} & Largest gain in the table \\\\')
    L.append('\\cellcolor{concgold}\\phantom{00} & Concentrated kernel regime (scale tables) \\\\')
    L.append('-- & Not run, or not defined for this cell \\\\')
    L.append('\\midrule')
    L.append('\\textbf{Test} & \\multicolumn{1}{p{0.78\\linewidth}}{Test F1 of the minority class (Private insurance), 10 seeds (0 to 9); per-cell difference tested with the exact paired sign-flip test on the 10 seed differences (two-sided, $2^{10}$ sign patterns), no multiplicity correction unless stated; W/T/L counts seeds above, equal, below.} \\\\')
    L.append('\\textbf{Band A} & \\multicolumn{1}{p{0.78\\linewidth}}{Untuned, the unmatched design: unweighted SVMs, $C=1$, same PCA-$q$ features; QSVM against the unweighted linear SVM.} \\\\')
    L.append('\\textbf{Band B} & \\multicolumn{1}{p{0.78\\linewidth}}{Class-weighted: the same features and the same balanced class weights on both sides; QSVM ($\\beta=1$ and $\\beta=\\frac14$) against balanced linear, balanced RBF and CV-tuned RBF SVMs.} \\\\')
    L.append('\\textbf{Band C} & \\multicolumn{1}{p{0.78\\linewidth}}{Best tuned classical model: logistic regression, RBF SVM, random forest, gradient boosting and MLP, each tuned by 5-fold CV on the training split; best chosen by CV F1, never on test.} \\\\')
    L.append('\\bottomrule')
    write('legend', 'definitions only (no data); sign-flip statistics from qml_exact.stats.paired_summary in the result folders cited in the other tables',
          'Legend: colour code, significance test and the three comparison bands.', 'legend', 'cl', '\n'.join(L), font='\\small', tcs=5, stretch=1.15, fit=False)


# ----------------------------------------------------------------------------- Table: ten public binary datasets (R2)
def uci():
    comp, ds, allr = rd('r2_comparison.csv'), rd('r2_datasets.csv'), rd('r2_all_results.csv')
    if not (comp and ds and allr):
        return
    nice = {'breast_cancer_wdbc': 'Breast cancer (WDBC)', 'ionosphere': 'Ionosphere', 'sonar': 'Sonar', 'spambase': 'Spambase', 'banknote': 'Banknote',
            'pima_diabetes': 'Pima diabetes', 'statlog_heart': 'Statlog heart', 'statlog_australian': 'Statlog Australian', 'statlog_german': 'Statlog German', 'ilpd': 'ILPD (liver)'}
    rows = {r['name']: int(r['n_rows']) for r in ds}
    prim = {}
    for r in comp:
        if r['qkind'] == 'primary_q' and r['qsvm'] == 'qsvm_b1' and r['metric'] == 'bal_acc':
            prim[(r['dataset'], r['baseline'])] = r
    acc = collections.defaultdict(list)
    for r in allr:
        if r['classifier'] in ('rf_orig', 'gb_orig'):
            acc[(r['dataset'], r['classifier'])].append(float(r['bal_acc']))
    L = ['\\toprule', hdr(['\\textbf{Dataset}', '\\textbf{Rows}', '$q$', '\\textbf{QSVM}', 'Linear', 'RBF', 'Tuned RBF', 'Random forest', 'Boosting', '\\multicolumn{2}{c}{QSVM minus RBF}', '\\multicolumn{2}{c}{QSVM minus linear}', '\\multicolumn{2}{c}{QSVM minus tuned RBF}']),
         '\\cmidrule(lr){10-11}\\cmidrule(lr){12-13}\\cmidrule(lr){14-15}', ' & & & & & & & & & $\\Delta$ & $p$ & $\\Delta$ & $p$ & $\\Delta$ & $p$ \\\\', '\\midrule']
    dr, dl, dc = [], [], []
    for d in [r['name'] for r in ds]:
        a, b, c = prim.get((d, 'rbf_bal')), prim.get((d, 'linear_bal')), prim.get((d, 'rbf_cv'))
        if not (a and b and c):
            continue
        dcv, pc = fl(c['delta']), fl(c['holm_two'])
        sc = status(dcv, pc, fl(c['wins']), fl(c['ties']), fl(c['losses']))
        dc.append(dcv)
        da, db = fl(a['delta']), fl(b['delta'])
        pa = fl(a['holm_two'])
        pb = fl(b['holm_better']) if db >= 0 else fl(b['holm_worse'])
        sa, sb = status(da, pa, fl(a['wins']), fl(a['ties']), fl(a['losses'])), status(db, pb, fl(b['wins']), fl(b['ties']), fl(b['losses']))
        dr.append(da)
        dl.append(db)
        L.append(' & '.join([nice.get(d, esc(d)), str(rows[d]), a['q'], f3(fl(a['mean_qsvm'])), f3(fl(b['mean_base'])), f3(fl(a['mean_base'])), f3(fl(c['mean_base'])),
                             f3(mean(acc[(d, 'rf_orig')])), f3(mean(acc[(d, 'gb_orig')])), cell(d3(da), sa), cell(pf(pa), sa), cell(d3(db), sb), cell(pf(pb), sb),
                             cell(d3(dcv), sc), cell(pf(pc), sc)]) + ' \\\\')
    L.append('\\midrule')
    L.append('\\rowcolor{gainblue}\\textbf{Mean difference} & & & & & & & & & ' + f'\\textbf{{{d3(mean(dr))}}} & & \\textbf{{{d3(mean(dl))}}} & & \\textbf{{{d3(mean(dc))}}} & \\\\')
    L.append('\\bottomrule')
    FACTS.append(f'UCI: {len(dr)} datasets, mean dBalAcc vs RBF {mean(dr):+.4f}, vs linear {mean(dl):+.4f}')
    write('uci', ['results/2026-11_method_uci_datasets/ (comparison.csv, all_results.csv, datasets.csv; primary = qsvm_b1 at q = min(8, d), balanced accuracy)'],
          'Ten public binary datasets (specified in advance): balanced accuracy of the class-balanced QSVM ($\\beta=1$, $q=8$, and $q=4$ for banknote) against class-balanced linear, RBF and tuned RBF SVMs on the same features, and random forest and gradient boosting on the original features; mean over 10 seeds.',
          'uci', 'lrrccccccrrrrrr', '\n'.join(L),
          legend=KEY5 + ' Differences are QSVM minus the baseline in balanced accuracy; $p$ is Holm-adjusted over the ten datasets (two-sided against the two RBF SVMs, one-sided in the direction of the difference against linear). Tuned RBF: $C$ and bandwidth chosen by inner cross-validation on the training rows. Random forest and boosting see the original, unscaled features and are a ceiling, not a like-for-like comparator.',
          font='\\footnotesize', tcs=3)


# ----------------------------------------------------------------------------- Table: MNIST and Fashion-MNIST (R5)
def mnist():
    comp = rd('r5_comparison.csv')
    if not comp:
        return
    names = [('mnist_7v9', 'MNIST 7 vs 9'), ('mnist_3v5', 'MNIST 3 vs 5'), ('mnist_4v9', 'MNIST 4 vs 9'), ('mnist_0v1', 'MNIST 0 vs 1'), ('mnist_10c', 'MNIST 10 classes'),
             ('fmnist_shirt_v_tshirt', 'Fashion shirt vs T-shirt'), ('fmnist_coat_v_pullover', 'Fashion coat vs pullover'), ('fmnist_10c', 'Fashion 10 classes')]
    base = [r for r in comp if r['protocol'] == 'fair' and r['band'] == 'A' and r['metric'] == 'acc' and r['qsvm'] == 'qsvm_b1']
    sel = {(r['task'], r['baseline']): r for r in base if float(r['N']) == 2000 and r['q'] == '16'}
    ahead = {b: sum(1 for r in base if r['baseline'] == b and fl(r['delta']) > 0) for b in ('linear', 'logreg', 'rbf', 'rbf_cv')}
    total = len({(r['task'], r['N'], r['q']) for r in base})
    L = ['\\toprule', hdr(['\\textbf{Task}', '\\textbf{QSVM}', 'Linear', 'Logistic', 'RBF', 'Tuned RBF', '\\multicolumn{2}{c}{QSVM minus linear}', '\\multicolumn{2}{c}{QSVM minus tuned RBF}']),
         '\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}', ' & & & & & & $\\Delta$ & $p$ & $\\Delta$ & $p$ \\\\', '\\midrule']
    for key, label in names:
        g = {b: sel.get((key, b)) for b in ('linear', 'logreg', 'rbf', 'rbf_cv')}
        if not all(g.values()):
            continue
        dl, dc = fl(g['linear']['delta']), fl(g['rbf_cv']['delta'])
        pl = fl(g['linear']['holm_better']) if dl >= 0 else fl(g['linear']['holm_worse'])
        pc = fl(g['rbf_cv']['holm_better']) if dc >= 0 else fl(g['rbf_cv']['holm_worse'])
        sl, sc = status(dl, pl, fl(g['linear']['wins']), fl(g['linear']['ties']), fl(g['linear']['losses'])), status(dc, pc, fl(g['rbf_cv']['wins']), fl(g['rbf_cv']['ties']), fl(g['rbf_cv']['losses']))
        L.append(' & '.join([label, f3(fl(g['linear']['mean_qsvm'])), f3(fl(g['linear']['mean_base'])), f3(fl(g['logreg']['mean_base'])), f3(fl(g['rbf']['mean_base'])), f3(fl(g['rbf_cv']['mean_base'])),
                             cell(d3(dl), sl), cell(pf(pl), sl), cell(d3(dc), sc), cell(pf(pc), sc)]) + ' \\\\')
        if key == 'mnist_10c':
            L.append('\\midrule')
    L.append('\\bottomrule')
    FACTS.append(f"MNIST: QSVM ahead of linear {ahead['linear']}, logreg {ahead['logreg']}, RBF {ahead['rbf']}, tuned RBF {ahead['rbf_cv']} of {total} settings")
    write('mnist', ['results/2026-11_method_mnist_fmnist/ (comparison.csv; protocol fair, band A, N = 2000, q = 16, accuracy; qsvm_b1)'],
          'MNIST and Fashion-MNIST under the fair protocol (Band A, untuned models): test accuracy of the QSVM ($\\beta=1$, 16 qubits, 2000 training images) against linear, logistic regression, RBF and a cross-validated RBF SVM; mean over 10 seeds.',
          'mnist', 'lcccccrrrr', '\n'.join(L),
          legend=KEY5 + f" Differences are QSVM minus the model; $p$ is Holm-adjusted over the {total} settings in the direction of the difference. Over all {total} settings (8 tasks, 3 training sizes, 2 qubit counts) the QSVM is ahead of linear in {ahead['linear']}, of logistic regression in {ahead['logreg']}, of the untuned RBF in {ahead['rbf']} and of the tuned RBF in {ahead['rbf_cv']}.",
          font='\\footnotesize', tcs=3)


# ----------------------------------------------------------------------------- Table: angle encodings (R3)
def encoding_range():
    comp = rd('r3_comparison.csv')
    if not comp:
        return
    fam = [r for r in comp if r['level'] == 'family']
    pooled = {(r['dataset'], r['model'], r['family']): r for r in fam if r['q'] == 'pooled'}
    FAMS = [('E0', 'E0: paper, MinMax to $[-1,1]$'), ('E0t', 'E0, MinMax fitted on train only'), ('E1', 'E1: linear to $[-\\pi,\\pi]$'), ('E2', 'E2: linear to $[-\\pi/2,\\pi/2]$'),
            ('E3', 'E3: $n$ repeats, angles to $[-\\pi/n,\\pi/n]$'), ('E4', 'E4: $n$ repeats, E0 angles over $n$'), ('E5', 'E5: quantile to uniform, $[-\\pi,\\pi]$'),
            ('E6', 'E6: arctan of standardised features'), ('E7', 'E7: rank-gauss, $\\pi x/3$')]
    panels = [[('mimic', 'medsiglip-448-v2', 'MedSigLIP v2'), ('mimic', 'rad-dino', 'RAD-DINO')],
              [('breast_cancer', 'breast_cancer', 'Breast cancer (WDBC)'), ('synthetic_noisy', 'synthetic_noisy', 'Noisy synthetic set')]]
    sub = '$F_1$ & $\\Delta$E0 & $\\Delta$lin & $\\Delta$RBF'
    L = ['\\toprule']
    for pi, panel in enumerate(panels):
        if pi:
            L.append('\\midrule')
        L.append('\\textbf{Encoding} & ' + ' & '.join(f'\\multicolumn{{4}}{{c}}{{{nm}}}' for _, _, nm in panel) + ' \\\\')
        L.append('\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}')
        L.append(' & ' + ' & '.join([sub] * len(panel)) + ' \\\\')
        L.append('\\midrule')
        for fk, label in FAMS:
            cells = [label]
            for ds, md, _ in panel:
                r = pooled.get((ds, md, fk))
                if r is None:
                    cells += ['--'] * 4
                    continue
                f1 = fl(r['f1_mean'])
                dE, pE = fl(r['d_vs_E0']), fl(r['holm_vs_E0'])
                dl, pl = fl(r['d_lin_own']), fl(r['holm_lin_own'])
                dr, pr = fl(r['d_rbf_own']), fl(r['holm_rbf_own'])
                if fk == 'E0':
                    cE = '--'
                else:
                    stE = None if pE is None else ('sw' if (dE > 0 and pE < 0.05) else ('sl' if (dE < 0 and pE < 0.05) else None))
                    cE = cell(d3(dE), stE)
                cl = cell(d3(dl), 'sw' if (pl is not None and dl > 0 and pl < 0.05) else None)
                cr = cell(d3(dr), 'sw' if (pr is not None and dr > 0 and pr < 0.05) else None)
                cells += [f3(f1), cE, cl, cr]
            L.append(' & '.join(cells) + ' \\\\')
    L.append('\\bottomrule')
    cellrows = [r for r in fam if r['family'] != 'E0t']
    n_edge = sum(1 for r in cellrows if r['edge_own_both'] == 'True')
    n_best = sum(1 for r in cellrows if r['edge_best'] == 'True')
    col = {(r['dataset'], r['model']): fl(r['collapse_frac']) for r in fam if r['q'] == 'pooled' and r['family'] == 'E5'}
    FACTS.append(f"R3 encodings: {len(cellrows)} family-level cells, edge over own linear and own RBF in {n_edge}, over the best of four in {n_best}; E5 collapse fraction {col}")
    write('encoding', ['results/2026-11_method_encoding_range/ (comparison.csv; family level, pooled over q = 4, 8, 11)'],
          'Eight angle encodings of the QSVM, pooled over $q=4$, 8 and 11 and 10 seeds: test $F_1$ of the positive class, the paired difference to the paper\'s encoding E0 ($\\Delta$E0), and to a class-balanced linear and RBF SVM on the encoding\'s own features ($\\Delta$lin, $\\Delta$RBF). MIMIC-CXR insurance with two encoders; two generality checks below.',
          'encoding', 'lrrrrrrrr', '\n'.join(L),
          legend="\\colorbox{winstrong}{\\strut\\ \\ }\\,better than E0, or QSVM ahead of the classical model\\quad\\colorbox{lossstrong}{\\strut\\ \\ }\\,worse than E0. Cells are coloured only when the Holm-adjusted test is below 0.05: $\\Delta$E0 two-sided over the 7 other families; $\\Delta$lin and $\\Delta$RBF one-sided over 8 families (a loss against a classical model is not tested one-sided and is never coloured). " + f" Family values are the means over the variants (E3: $n=1$ to 4, E4: $n=2$ to 4, E6: two scales). The QSVM has an edge over both its own linear and its own RBF model in {n_edge} of {len(cellrows)} family-level cells (pooled and per qubit count, four data sets) and over the best of four classical models in {n_best}.",
          font='\\footnotesize', tcs=3)


# ----------------------------------------------------------------------------- Table: second chest X-ray set (R4)
CHX_NAMES = {'qsvm_unbal': 'QSVM', 'qsvm_bal': 'QSVM', 'qsvm_bal_b0.25': 'QSVM, $\\beta=0.25$', 'svm_linear_unbal': 'Linear', 'svm_rbf_unbal': 'RBF', 'svm_linear_bal': 'Linear', 'svm_rbf_bal': 'RBF',
             'svm_rbf_cv': 'Tuned RBF', 'logreg_bal': 'Logistic'}
CHX_ENC = [('medsiglip', 'MedSigLIP'), ('rad-dino', 'RAD-DINO'), ('xraysiglip', 'XraySigLIP'), ('vit-b32-timm', 'ViT-B/32 (timm)')]


def chexpert():
    comp, cm = rd('r4_comparison.csv'), rd('r4_cell_means.csv')
    if not (comp and cm):
        return
    # ---- means per encoder (mean over the 4 qubit counts of the per-cell means over 10 splits)
    cols = ['qsvm_unbal', 'svm_linear_unbal', 'svm_rbf_unbal', 'qsvm_bal', 'qsvm_bal_b0.25', 'svm_linear_bal', 'svm_rbf_bal', 'svm_rbf_cv', 'logreg_bal']
    acc = collections.defaultdict(list)
    for r in cm:
        acc[(r['model'], r['classifier'])].append(fl(r['f1']))
    L = ['\\toprule', '\\textbf{Encoder} & \\multicolumn{3}{c}{Band A, unweighted} & \\multicolumn{6}{c}{Band B, class-weighted} \\\\', '\\cmidrule(lr){2-4}\\cmidrule(lr){5-10}',
         ' & ' + ' & '.join(CHX_NAMES[c] for c in cols) + ' \\\\', '\\midrule']
    allv = collections.defaultdict(list)
    for key, nm in CHX_ENC:
        vals = [mean(acc[(key, c)]) for c in cols]
        for c, v in zip(cols, vals):
            allv[c].append(v)
        best = max(v for v in vals[3:] if v is not None)
        L.append(' & '.join([nm] + [(f'\\best{{{f3(v)}}}' if (i >= 3 and v == best) else f3(v)) for i, v in enumerate(vals)]) + ' \\\\')
    L.append('\\midrule')
    L.append('\\rowcolor{gainblue}\\textbf{Mean over encoders} & ' + ' & '.join(f'\\textbf{{{f3(mean(allv[c]))}}}' for c in cols) + ' \\\\')
    L.append('\\bottomrule')
    FACTS.append('R4 chexpert mean F1 over encoders: ' + ', '.join(f'{c} {mean(allv[c]):.3f}' for c in cols))
    write('chexpert_means', ['results/2026-11_method_chexpert_insurance/ (cell_means.csv; mean test F1 of the positive class, Private insurance, over q = 4, 8, 11, 16 and 10 patient-grouped splits)'],
          'Second chest X-ray set (CheXpert test part, 615 images of 513 patients, positive class Private insurance = 51.5 percent): mean test $F_1$ of the positive class per encoder, over $q=4$, 8, 11, 16 and 10 patient-grouped splits. Bold: best class-weighted model of the row.',
          'chexpert_means', 'lrrrrrrrrr', '\n'.join(L),
          legend='Band A uses unweighted SVMs, Band B class-weighted ones (the same weights on both sides); the QSVM has $\\beta=1$ unless stated. The classes are close to balanced here (in MIMIC the positive class is the minority).',
          font='\\footnotesize', tcs=3)
    # ---- paired comparisons per cell
    cells = [r for r in comp if r['metric'] == 'test_f1' and r['model'] != 'ALL' and r['q'] != '0']
    order = [('A', 'qsvm_unbal', 'svm_linear_unbal'), ('A', 'qsvm_unbal', 'svm_rbf_unbal'), ('B', 'qsvm_bal', 'svm_linear_bal'), ('B', 'qsvm_bal', 'svm_rbf_bal'), ('B', 'qsvm_bal', 'svm_rbf_cv'),
             ('B', 'qsvm_bal', 'logreg_bal'), ('B', 'qsvm_bal_b0.25', 'svm_linear_bal'), ('B', 'qsvm_bal_b0.25', 'svm_rbf_bal'), ('B', 'qsvm_bal_b0.25', 'svm_rbf_cv'), ('B', 'qsvm_bal_b0.25', 'logreg_bal')]
    L = ['\\toprule', hdr(['\\textbf{Band}', '\\textbf{QSVM}', '\\textbf{Baseline}', '$F_1$ QSVM', '$F_1$ base', 'Mean $\\Delta$', 'Ahead', 'Behind', 'Ahead $p<0.05$', 'Behind $p<0.05$']), '\\midrule']
    prev = None
    for band, a, b in order:
        rs = [r for r in cells if r['qsvm'] == a and r['baseline'] == b and r['band'] == band]
        if len(rs) != 16:
            continue
        if prev is not None and prev != band:
            L.append('\\midrule')
        prev = band
        d = [fl(r['delta_mean']) for r in rs]
        pv = [fl(r['p_signflip_two_sided']) for r in rs]
        ahead, behind = sum(1 for x in d if x > 0), sum(1 for x in d if x < 0)
        sa, sb = sum(1 for x, q in zip(d, pv) if x > 0 and q < 0.05), sum(1 for x, q in zip(d, pv) if x < 0 and q < 0.05)
        md = mean(d)
        st = 'sw' if (sa > 0 and sb == 0 and ahead > behind) else ('sl' if (sb > 0 and sa == 0 and behind > ahead) else None)
        L.append(' & '.join([band, CHX_NAMES[a], CHX_NAMES[b], f3(mean([fl(r['qsvm_mean']) for r in rs])), f3(mean([fl(r['base_mean']) for r in rs])), d3(md),
                             str(ahead), str(behind), cell(str(sa), 'sw' if sa else None), cell(str(sb), 'sl' if sb else None)]) + ' \\\\')
        FACTS.append(f'R4 {a} vs {b}: mean delta {md:+.4f}, ahead {ahead}, behind {behind}, ahead p<0.05 {sa}, behind p<0.05 {sb}')
    L.append('\\bottomrule')
    write('chexpert', ['results/2026-11_method_chexpert_insurance/ (comparison.csv, test_f1; 16 cells = 4 encoders x 4 qubit counts)'],
          'Second chest X-ray set (CheXpert), QSVM against classical SVMs: mean test $F_1$ over the 16 cells (4 encoders, $q=4$, 8, 11, 16; 10 patient-grouped splits each), the mean paired difference, and the number of cells in which the QSVM is ahead or behind, in total and at $p<0.05$ (per-cell exact sign-flip test, two-sided, not adjusted across cells).',
          'chexpert', 'llccccrcccc'[:10], '\n'.join(L),
          legend='Bands as in the main text: A unweighted, B class-weighted. $\\Delta$ is QSVM minus the baseline. With 16 cells and no adjustment about one cell in twenty is expected below 0.05 by chance in each direction. The tuned RBF predicts no positive in 10 percent of its runs in this set.',
          font='\\footnotesize', tcs=3)


# ----------------------------------------------------------------------------- NVIDIA paper: multi-GPU scaling, GPU types, MNIST at their qubit range (R7, R7b, R7c, R5b)
def _jl(name):
    import json
    p = os.path.join(DATA, name)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def multigpu():
    mpi = [r for r in _jl('r7_mpi_results.jsonl') if r['tag'].startswith('main_')]
    if not mpi:
        return
    split = _jl('r7_split_merged.jsonl')
    h200 = [r for r in _jl('r7c_results.jsonl') if r['tag'].startswith('h200_')]
    a6000 = [r for r in _jl('r7c_a6000_results.jsonl') if r['tag'].startswith('a6000_')]
    h100 = [r for r in _jl('r7c_h100_results.jsonl') if r['tag'].startswith('h100_')]
    NEWG = ('H100', 'H200')
    r7g = [r for r in _jl('r7g_h100_results.jsonl') if r['tag'].startswith('h100_')]
    r7h = [r for r in _jl('r7h_a6000_results.jsonl') if r['tag'].startswith('a6000_')]
    r7hb = [r for r in _jl('r7hb_l40s_results.jsonl') if r['tag'].startswith('l40s_')]
    h200s = [r for r in (rd('mg_h200_same_node_summary.csv') or []) if r['gpu_type'] == 'h200']   # summary file: one line per configuration and GPU count
    l40ss = [r for r in (rd('mg_l40s_same_node_summary.csv') or []) if r['gpu_type'] == 'l40s']   # same layout, the later L40S series with 1, 2 and 4 GPUs
    import statistics

    def same_node_rows(gpu, recs, gset, notrun=()):
        by = {}
        for r in recs:
            by.setdefault((r['q'], r['n'], r['ranks']), []).append(r)
        out = []
        for (q, n) in sorted({(k[0], k[1]) for k in by}):
            med = {g: statistics.median(x['total_s'] for x in by[(q, n, g)]) for g in gset if (q, n, g) in by}
            for g in sorted(set(gset) | set(notrun)):
                pairs = by[(q, n, 1)][0]['pairs']
                lab = f"\\new{{{gpu}}} & \\new{{{q}}} & \\new{{{n} ({pairs:,})}} & \\new{{{g}}} & \\new{{MPI, same node (median of 3)}}"
                if g in notrun:
                    out.append(lab + ' & \\new{not run} & \\new{not run} & \\new{not run} \\\\')
                    continue
                sp = med[1] / med[g]
                eff = sp / g
                spc = f'\\new{{{sp:.2f}$\\times$}}'
                if g == 4 and sp >= 3.6:
                    spc = '\\scell{' + spc + '}'
                out.append(lab + f' & \\new{{{med[g]:.1f}}} & {spc} & \\new{{{f3(eff)}}} \\\\')
                if g == 4:
                    facts.append(f'{gpu} same node q={q} N={n}: 4 GPUs {sp:.2f}x (efficiency {eff:.3f}, median of 3)')
                if g == 2 and 4 not in gset:
                    facts.append(f'{gpu} same node q={q} N={n}: 2 GPUs {sp:.2f}x (efficiency {eff:.3f}, median of 3)')
        return out

    def same_node_rows_summary(gpu, rows):
        """Same-node rows from a summary file that stores the medians of the repeats and the speed-up against the same-node one-GPU median."""
        out = []
        for r in sorted(rows, key=lambda r: (int(r['q']), int(r['n']), int(r['gpus']))):
            q, n, g, k = int(r['q']), int(r['n']), int(r['gpus']), int(r['n_runs'])
            sp, eff = fl(r['speedup_vs_same_node_1gpu_median']), fl(r['efficiency'])
            lab = f"\\new{{{gpu}}} & \\new{{{q}}} & \\new{{{n} ({n * (n - 1) // 2:,})}} & \\new{{{g}}} & \\new{{MPI, same node (median of {k})}}"
            spc = f'\\new{{{sp:.2f}$\\times$}}'
            if g == 4 and sp >= 3.6:
                spc = '\\scell{' + spc + '}'
            out.append(lab + f" & \\new{{{fl(r['median_total_s']):.1f}}} & {spc} & \\new{{{f3(eff)}}} \\\\")
            if g == 4:
                facts.append(f'{gpu} same node q={q} N={n}: 4 GPUs {sp:.2f}x (efficiency {eff:.3f}, median of {k})')
        return out
    SAME = {}
    SLOWBASE = ('H200', 128, 200)  # 1-GPU baseline on another node than the multi-GPU runs

    def runs(recs):
        d = {}
        for r in recs:
            d[(r['q'], r['n'], r['ranks'])] = r
        return d
    facts = []
    L = ['\\toprule', hdr(['\\textbf{GPU}', '$q$', '\\textbf{$N$ (pairs)}', '\\textbf{GPUs}', '\\textbf{Scheme}', 'Total s', 'Speed-up', 'Efficiency']), '\\midrule']
    SAME['H100'] = same_node_rows('H100', r7g, (1, 2, 4)) if r7g else []
    SAME['RTX A6000'] = same_node_rows('RTX A6000', r7h, (1, 2, 4)) if r7h else []
    SAME['L40S'] = same_node_rows_summary('L40S', l40ss) if l40ss else (same_node_rows('L40S', r7hb, (1, 2), notrun=(4,)) if r7hb else [])
    if l40ss:
        ls = {(int(r['q']), int(r['gpus'])): r for r in l40ss}
        l4 = [fl(ls[(q, 4)]['speedup_vs_same_node_1gpu_median']) for q in (64, 128)]
        l2 = [fl(ls[(q, 2)]['speedup_vs_same_node_1gpu_median']) for q in (64, 128)]
        lspread = max(fl(r['spread_1gpu_max_over_min']) for r in l40ss)
        lrun = sum(int(r['n_runs']) for r in l40ss)
        assert min(l4) >= 3.6 and min(l2) >= 1.8 and len({r['node'] for r in l40ss}) == 1, 'the legend of the multi-GPU table states that both rules hold on L40S'
        e2 = {}
        for r in r7hb:
            e2.setdefault((r['q'], r['ranks']), []).append(r['total_s'])
        import statistics as _st
        early = [_st.median(e2[(q, 1)]) / _st.median(e2[(q, 2)]) for q in (64, 128)] if r7hb else None
        l40s_note = ('The same-node rows of RTX A6000 (node A, 1, 2 and 4 GPUs) are built the same way: 4-GPU speed-ups 3.93 and 3.81, so the rule holds there too. '
                     f'The L40S same-node rows (node F, {lrun} runs in one allocation) are built from the summary file of a later series: '
                     f'{l4[0]:.2f} and {l4[1]:.2f} on four GPUs, so the rule holds on the L40S as well, and {l2[0]:.2f} and {l2[1]:.2f} on two; '
                     f'the three one-GPU times differ by at most {(lspread - 1) * 100:.1f} percent. '
                     + 'The CPU count differs between series (4 CPUs on A6000, 16 on H100; effect untested).')
        assert early is None or min(early) >= 1.8   # the earlier one- and two-GPU same-node series on another L40S node is stated in the text only
    else:
        l40s_note = ('The same-node rows of RTX A6000 (node A, 1, 2 and 4 GPUs) and L40S (node B, 1 and 2 GPUs; the four-GPU run was not made in that series) are built the same way: '
                     '4-GPU speed-ups 3.93 and 3.81 on A6000, so the rule holds there too, and 2-GPU speed-ups 1.97 and 1.96 on L40S, above the 1.8 set for two GPUs. '
                     'The CPU count differs between series (4 CPUs on A6000 and L40S, 16 on H100; effect untested).')
    SAME['H200'] = same_node_rows_summary('H200', h200s) if h200s else []
    if h200s:
        hs = {(int(r['q']), int(r['gpus'])): r for r in h200s}
        s4 = [fl(hs[(q, 4)]['speedup_vs_same_node_1gpu_median']) for q in (64, 128)]
        s2 = [fl(hs[(q, 2)]['speedup_vs_same_node_1gpu_median']) for q in (64, 128)]
        spread = max(fl(r['spread_1gpu_max_over_min']) for r in h200s)
        nrun = sum(int(r['n_runs']) for r in h200s)
        assert min(s4) >= 3.6 and min(s2) >= 1.8, 'the legend of the multi-GPU table states that both rules hold on H200'
        h200_note = (f'The H200 same-node rows (node E, {nrun} runs in one allocation, 8 CPUs) are built the same way from the summary file of that series: '
                     f'{s4[0]:.2f} and {s4[1]:.2f} on four GPUs, so the rule holds there as well, and {s2[0]:.2f} and {s2[1]:.2f} on two; '
                     f'the three one-GPU times differ by at most {(spread - 1) * 100:.1f} percent. '
                     'All speed-ups are ratios of the kernel computation time, without the start-up of the processes and the assembly and writing of the kernel matrix.')
    else:
        h200_note = 'The H200 same-node series was not run.'
    prev = None
    for gpu, recs in (('L40S', mpi), ('RTX A6000', a6000), ('H100', h100), ('H200', h200)):
        if prev:
            L.extend(SAME.pop(prev, []))
        d = runs(recs)
        if not d:
            continue
        prev = gpu
        if L[-1] != '\\midrule':
            L.append('\\midrule')
        for (q, n) in sorted({(k[0], k[1]) for k in d}):
            one = d.get((q, n, 1))
            for g in (1, 2, 4):
                r = d.get((q, n, g))
                if r is None:
                    continue
                sp = one['total_s'] / r['total_s'] if one else None
                eff = sp / g if sp else None
                st = 'sw' if (g == 4 and sp is not None and sp >= 3.6) else None
                if gpu in NEWG:
                    slow = (gpu, q, n) == SLOWBASE
                    tot = f"{r['total_s']:.1f}" + ('$^{\\dagger}$' if slow and g == 1 else '')
                    spt = f'{sp:.2f}$\\times$' + ('$^{\\dagger}$' if slow and g > 1 else '')
                    cells = [gpu, str(q), f"{n} ({r['pairs']:,})", str(g), 'MPI' + (', different nodes' if gpu in NEWG else ''), tot, spt, f3(eff)]
                    L.append(' & '.join('\\new{' + c + '}' for c in cells) + ' \\\\')
                else:
                    L.append(' & '.join([gpu, str(q), f"{n} ({r['pairs']:,})", str(g), 'MPI', f"{r['total_s']:.1f}", cell(f'{sp:.2f}$\\times$' if sp else '--', st), f3(eff) if eff else '--']) + ' \\\\')
                if g == 4 and sp:
                    facts.append(f'{gpu} q={q} N={n}: 4 GPUs {sp:.2f}x (efficiency {eff:.3f})')
            if gpu == 'L40S':
                for r in split:
                    if r['q'] == q and r['n'] == n and r['size'] in (4, 6):
                        L.append(' & '.join([gpu, str(q), f"{n} ({r['pairs']:,})", str(r['size']), 'split into one-GPU jobs', f"{r['mpi_equivalent_total_s']:.1f}", cell(f"{r['speedup_mpi_equiv']:.2f}$\\times$", 'sw' if r['size'] == 6 else None), f3(r['efficiency_mpi_equiv'])]) + ' \\\\')
                        facts.append(f"L40S q={q} N={n}: split into {r['size']} one-GPU jobs {r['speedup_mpi_equiv']:.2f}x (efficiency {r['efficiency_mpi_equiv']:.3f}, kernel difference {r['max_abs_diff_to_1gpu']})")
    if prev:
        L.extend(SAME.pop(prev, []))
    if L[-1] == '\\midrule':
        L.pop()
    L.append('\\bottomrule')
    FACTS.append('NVIDIA multi-GPU: ' + '; '.join(facts))
    write('multigpu', ['results/2026-11_method_mpi_scaling/ (out/results.jsonl, out_split/merged.jsonl, out_a6000/results.jsonl' + (', out_h100/results.jsonl' if h100 else '') + (', out_r7g_h100/results.jsonl' if r7g else '') + (', out_r7h_a6000/results.jsonl' if r7h else '') + (', out_r7hb_l40s/results.jsonl' if r7hb else '') + (', out_h200/results.jsonl' if h200 else '') + ')'] + (['results/2026-11_multigpu_h200_same_node/ (summary.csv)'] if h200s else []) + (['results/2026-11_multigpu_l40s_same_node/ (summary.csv)'] if l40ss else []),
          'Multi-GPU scaling of the per-rank scheme of \\citet{chen2025cutn}: total time of the kernel matrix on synthetic data, speed-up against one GPU of the same type, and the same scheme run as one-GPU jobs when no single job can hold the GPUs (six; and four as a check).',
          'multigpu', 'lrrrlrrr', '\n'.join(L),
          legend='MPI rows: one rank per GPU on one node, the functions of the reference code unchanged. Split rows: every rank is a separate one-GPU job, because the scheduler did not grant six GPUs of this type to one job; the time is the sum over the phases of the slowest rank, as the barriers of the MPI run measure it, the MPI gather (6 ms and 0.54 s in the four-GPU runs) is not exercised. The kernels assembled from the parts equal the one-GPU kernel exactly (largest absolute difference 0.0). RTX A6000: one configuration, one and two GPUs (the four-GPU job could not start). \\new{H100 and H200: both configurations, one, two and four GPUs; in the different-nodes rows every multi-GPU run is on a different node from its one-GPU baseline, and the kernels equal the one-GPU kernel (largest absolute difference 0.0). On different nodes the rule of a speed-up of at least 3.6 on four GPUs fails on both GPU types (2.92 and 2.46 on H100, 2.56 and 4.55 on H200). The H100 same-node rows are one allocation on one node with three repeats per GPU count (median shown, speed-up against the same-node one-GPU median): 3.97 and 3.80 on four GPUs, so the rule holds there and the earlier shortfall on H100 was a node-to-node effect. ' + l40s_note + ' The first H200 speed-up of 4.55$\\times$ compared a one-GPU baseline on node C with a four-GPU run on node D, and the one-GPU time on node D is about 19 percent below that on node C. ' + h200_note + ' $^{\\dagger}$ The H200 one-GPU baseline at $q=128$ is on a different node from the four-GPU run (see below), which inflates the speed-ups of that configuration, so the 4.55$\\times$ is not shaded.} Green: speed-up of at least 3.6 on four GPUs, or measured on six.',
          font='\\footnotesize', tcs=3, stretch=0.87)   # 47 rows and a long legend: closer rows keep the float on one page


def gputypes():
    S, T = rd('r7b_summary.csv'), rd('r7b_timings.csv')
    if not S or not T:
        return
    names = {'h200': 'H200', 'l40s': 'L40S', 'h100': 'H100 (80 GB, HBM3)', 'a100': 'A100 (80 GB, PCIe)', 'rtx_a6000': 'RTX A6000'}
    L = ['\\toprule', hdr(['\\textbf{GPU}', '\\multicolumn{4}{c}{Time of one pair, s}', '\\multicolumn{2}{c}{Contraction only, s}', '\\multicolumn{2}{c}{Exponent of time against $q$}']),
         '\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}', ' & $q=128$ & 256 & 784 & 4096 & $q=128$ & 784 & total & contraction \\\\', '\\midrule']
    ex = []
    for g in ['h200', 'l40s', 'h100', 'a100', 'rtx_a6000']:
        r = [x for x in S if x['gpu'] == g]
        if not r:
            continue
        r = r[0]
        t4096 = [x for x in T if x['gpu'] == g and x['q'] == '4096']
        L.append(' & '.join([names[g], f2(fl(r['total_q128'])), f2(fl(r['total_q256'])), f'{fl(r["total_q784"]):.1f}', f'{fl(t4096[0]["total_s"]):.0f}' if t4096 else '--',
                             f3(fl(r['contract_q128'])), f3(fl(r['contract_q784'])), f2(fl(r['exponent_total'])), f2(fl(r['exponent_contraction']))]) + ' \\\\')
        ex.append(f"{g}: total {r['exponent_total']}, contraction {r['exponent_contraction']}")
    L.append('\\bottomrule')
    FACTS.append('NVIDIA GPU types: exponents ' + '; '.join(ex))
    write('gputypes', ['results/2026-11_method_mpi_scaling/ (r7b_summary.csv, r7b_timings.csv; the authors\' single-GPU benchmark script, unchanged, one data pair)'],
          'The single-pair benchmark of \\citet{chen2025cutn} on five GPU types: time of one pair (circuit and expression, operands, path search with autotune, contraction) at 128, 256, 784 and 4096 qubits, the contraction alone, and the exponent of the time against the number of qubits $q$ over $q=64$ to 784.',
          'gputypes', 'lrrrrrrrr', '\n'.join(L),
          legend='An exponent below 2 means the growth is slower than quadratic. For one pair the path search with autotune is 94 to 96 percent of the total at 784 qubits and 99 percent at 4096 (the contraction is what a kernel matrix repeats for every pair).',
          font='\\footnotesize', tcs=3)


def nvidia_mnist():
    A, B = rd('r5b_partA.csv'), rd('r5b_by_q.csv')
    if not (A and B):
        return
    L = ['\\toprule', hdr(['$q$', '\\textbf{Train / validation}', 'Largest diff.', 'Near-zero share', '\\textbf{Their kernel}', 'Exact kernel', 'Linear', 'RBF', 'Tuned RBF', 'Logistic']), '\\midrule']
    for r in A:
        L.append(' & '.join([r['q'], f"{r['n_train']} / {r['n_val']}", '0.0' if fl(r['max_abs_diff']) == 0 else f"{fl(r['max_abs_diff']):.1e}", f3(fl(r['share_near_zero'])), cell(f3(fl(r['acc_their'])), 'sl' if fl(r['acc_their']) < 0.7 else 'l'),
                             f3(fl(r['acc_exact'])), f3(fl(r['acc_linear'])), f3(fl(r['acc_rbf'])), f3(fl(r['acc_rbf_cv'])), f3(fl(r['acc_logreg']))]) + ' \\\\')
    L.append('\\bottomrule')
    write('nvidia_mnist_a', ['results/2026-11_method_mnist_fmnist/r5b_partA.csv'],
          'The authors\' kernel code on MNIST 7 against 9 with their literal protocol, run on six GPUs: agreement with the exact matrix-product-state kernel and validation accuracy (200 samples at $q=128$ with 800 training samples; 20 samples at $q=784$ raw pixels with 100 training samples).',
          'nvidia_mnist_a', 'lrrrrrrrrr', '\n'.join(L),
          legend='Largest diff.: largest absolute difference to the exact kernel over all entries (their code rounds to 8 decimals). Near-zero share: share of off-diagonal training-kernel entries below $10^{-3}$. At 784 qubits both kernels are the identity matrix, so the classifier predicts one class.',
          font='\\footnotesize', tcs=3)
    L = ['\\toprule', hdr(['$q$', '\\multicolumn{2}{c}{Near-zero share}', '\\multicolumn{4}{c}{Accuracy, mean over 8 tasks and 2 sizes}', '\\multicolumn{3}{c}{MNIST 7 vs 9, $N=2000$}', '\\multicolumn{2}{c}{Cells ahead of tuned RBF}']),
         '\\cmidrule(lr){2-3}\\cmidrule(lr){4-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-12}', ' & $\\beta=1$ & rule & QSVM $\\beta=1$ & QSVM rule & Tuned RBF & Linear & QSVM $\\beta=1$ & QSVM rule & Tuned RBF & mean & $p<0.05$ \\\\', '\\midrule']
    for r in B:
        L.append(' & '.join([r['q'], f3(fl(r['conc_b1'])), f3(fl(r['conc_bw'])), cell(f3(fl(r['acc_b1'])), 'sl' if fl(r['acc_b1']) < 0.7 else None), f3(fl(r['acc_bw'])), f3(fl(r['acc_rbf_cv'])), f3(fl(r['acc_linear'])),
                             cell(f3(fl(r['acc79_b1'])), 'sl' if fl(r['acc79_b1']) < 0.7 else None), f3(fl(r['acc79_bw'])), f3(fl(r['acc79_rbf_cv'])), f"{r['ahead']} of {r['cells']}", r['sig_ahead']]) + ' \\\\')
    L.append('\\bottomrule')
    tot = sum(int(r['ahead']) for r in B)
    FACTS.append(f"NVIDIA MNIST range: ahead on the mean in {tot} cells, significant {sum(int(r['sig_ahead']) for r in B)} of {sum(int(r['cells']) for r in B)}")
    write('nvidia_mnist_b', ['results/2026-11_method_mnist_fmnist/r5b_by_q.csv'],
          'MNIST and Fashion-MNIST at the qubit range of \\citet{chen2025cutn} (exact matrix-product-state kernel, ten seeds; QSVM and linear SVM at $C=1$, RBF SVM tuned): concentration of the training kernel, accuracy of the QSVM at the angle scale of their code ($\\beta=1$) and with the bandwidth rule $\\beta=1/\\sqrt{q/16}$, the tuned RBF and linear SVMs, and the cells in which the QSVM is ahead of the cross-validated RBF.',
          'nvidia_mnist_b', 'lrrrrrrrrrrr', '\n'.join(L),
          legend='Near-zero share: share of off-diagonal training-kernel entries below $10^{-3}$. Eight tasks (MNIST pairs and 10 classes, Fashion-MNIST pairs and 10 classes), $N=1000$ and 2000 training images, $q=784$ uses raw pixels; the accuracy columns are the unweighted band; "cells ahead" covers both bands (unweighted and class-weighted), so each $q$ has 64 cells (eight tasks, two sizes, two bands, two QSVM variants), counts mean differences above zero, and $p<0.05$ counts Holm-adjusted one-sided tests within each family; with ten seeds and this family size the smallest attainable adjusted $p$ is 0.156, so that count cannot be nonzero. Red: accuracy near chance.',
          font='\\footnotesize', tcs=3)


# ----------------------------------------------------------------------------- equivalence tests (R6) and ten times more data (N5)
def equivalence():
    E = rd('r6_equivalence_summary.csv')
    if not E:
        return
    want = [('Band B: QSVM against class-weighted RBF', 'step4', 'qsvm_bal vs svm_rbf_bal', 'all'),
            ('Band B: QSVM against class-weighted linear', 'step4', 'qsvm_bal vs svm_linear_bal', 'all'),
            ('Band B: QSVM against tuned RBF', 'step4', 'qsvm_bal vs svm_rbf_cv', 'all'),
            ('Best tuned classical model on the same reduced features', 'r1', 'qsvm_bal vs best_cv', 'all'),
            ('Ten public datasets: QSVM against class-balanced RBF', 'r2', 'qsvm_b1 vs rbf_bal', 'all'),
            ('MNIST and Fashion-MNIST: QSVM (tuned $C$) against tuned RBF, unweighted', 'r5', 'qsvm_b1_cvC vs rbf_cv (tuned)', 'fair|bandA|allN'),
            ('MNIST and Fashion-MNIST: QSVM (tuned $C$) against tuned RBF, class-weighted', 'r5', 'qsvm_b1_cvC vs rbf_cv (tuned)', 'fair|bandB|allN'),
            ('Ten public datasets: QSVM against class-balanced linear', 'r2', 'qsvm_b1 vs linear_bal', 'all'),
            ('Second chest set: QSVM against class-weighted linear', 'r4', 'qsvm_bal vs svm_linear_bal', 'all'),
            ('Band A: QSVM against unweighted linear', 'step4', 'qsvm_unbal vs svm_linear_unbal (Band A)', 'all'),
            ('QSVM against random forest (reduced features)', 'r1', 'qsvm_bal vs rf', 'all')]
    L = ['\\toprule', hdr(['\\textbf{Comparison}', 'Cells', 'Mean diff.', '90\\% interval', 'Bound', 'Tie at 0.02']), '\\midrule']
    facts = []
    for label, st, comp, sub in want:
        r = [x for x in E if x['set'] == st and x['comparison'] == comp and x['subset'] == sub]
        if len(r) != 1:
            continue
        r = r[0]
        ok = r['set_equiv_0.02'] == 'True'
        md, lo, hi, bd = fl(r['mean_diff']), fl(r['ci90_lo']), fl(r['ci90_hi']), fl(r['bound'])
        L.append(' & '.join([label, r['n_cells'], d3(md), ci(lo, hi), f'{bd:.3f}', cell('yes', 'w') if ok else cell('no', 'l')]) + ' \\\\')
        facts.append(f'{st} {comp} {sub}: {md:+.4f} bound {bd:.4f} {ok}')
    L.append('\\bottomrule')
    FACTS.append('Equivalence: ' + '; '.join(facts))
    write('equivalence', ['results/2026-11_method_equivalence/ (equivalence_summary.csv, set-level rows)'],
          'How tight are the ties? Equivalence of the QSVM and classical models: mean paired difference (QSVM minus classical, F$_1$ or balanced accuracy or accuracy points), its 90\\% interval (seed-cluster and cell-level bootstrap), and the bound, the smallest margin within which the whole interval lies.',
          'equivalence', 'lrrcrc', '\n'.join(L),
          legend='A tie is called at the margin 0.02 when the bound is below it. The cells share seeds and images, so the intervals are descriptive; the small test sets (sonar, heart, ionosphere, the 615-image chest set) cannot show a tie at 0.02 whatever the means. The two "no" rows against linear models are the QSVM being ahead (ionosphere, sonar) or the sample being too small; Band A is the advantage over a collapsed linear SVM.',
          font='\\footnotesize', tcs=3)


def larger_n():
    rows = rd('n5_comparison_pooled.csv')
    txt = open(os.path.join(DATA, 'n5_summary.md'), encoding='utf-8').read() if os.path.exists(os.path.join(DATA, 'n5_summary.md')) else None
    if not (rows and txt):
        return
    bands = {}
    cur = None
    mode = False
    for line in txt.split('\n'):
        if line.startswith('## Band A'):
            cur = 'A'
        elif line.startswith('## Band B'):
            cur = 'B'
        if line.startswith('### Mean F1'):
            mode = True
            continue
        if line.startswith('###') and not line.startswith('### Mean F1'):
            mode = False
        if mode and cur and line.startswith('| ') and line[2].isdigit():
            c = [x.strip() for x in line.strip('|').split('|')]
            bands.setdefault(cur, {})[int(c[0])] = c[1:]
    gap = {}
    for r in rows:
        if r['qsvm'] == 'qsvm_b1' and r['classical'] in ('rbf', 'linear'):
            gap[(r['label'], r['classical'], int(r['N']))] = fl(r['gap'])
    lab = {'A': 'pe', 'B': 'sd'}
    L = ['\\toprule', hdr(['\\textbf{Band}', '\\textbf{Training studies}', 'Linear', 'Logistic', 'RBF', '\\textbf{QSVM}', 'QSVM $-$ RBF', 'QSVM $-$ linear']), '\\midrule']
    facts = []
    for b in ('A', 'B'):
        for n in sorted(bands.get(b, {})):
            v = bands[b][n]                                   # linear, logreg, rbf, rbf_cv, qsvm_b1, qsvm_b0.25
            g_r, g_l = gap.get((lab[b], 'rbf', n)), gap.get((lab[b], 'linear', n))
            L.append(' & '.join([b, f'{n:,}', f3(fl(v[0])), f3(fl(v[1])), f3(fl(v[2])), f3(fl(v[4])), cell(d3(g_r), status(g_r, None)), cell(d3(g_l), status(g_l, None))]) + ' \\\\')
            facts.append(f'{b} {n}: qsvm {v[4]} rbf {v[2]} linear {v[0]} d_rbf {g_r:+.4f} d_lin {g_l:+.4f}')
        if b == 'A':
            L.append('\\midrule')
    L.append('\\bottomrule')
    FACTS.append('Larger N: ' + '; '.join(facts))
    write('larger_n', ['results/2026-11_method_larger_n/ (summary.md, comparison_pooled.csv)'],
          'Ten times more data: mean test F$_1$ of the positive class for 2,000 to 20,000 training studies (20,000 CheXpert-labelled MIMIC-CXR studies, two encoders at $q=8$ and 16, ten random draws per size, pooled over the four settings) for pleural effusion (Band A, untuned models) and support devices (Band B, class-weighted models), and the QSVM minus RBF and minus linear.',
          'larger_n', 'lrrrrrrr', '\n'.join(L),
          legend='The insurance label exists only for the smaller cohort, so these are other labels. The differences are the paired differences of the draws, not differences of the rounded means. The settings share draws, so per-size intervals are optimistic; the difference to the RBF stays within 0.002 at every size and the QSVM is at most about one F$_1$ point ahead of the linear models at 20,000 studies.',
          font='\\footnotesize', tcs=3)


def pooling_patch():
    rows = rd('k_vit16_cells.csv')
    txt = open(os.path.join(DATA, 'k_vit16_readings.md'), encoding='utf-8').read() if os.path.exists(os.path.join(DATA, 'k_vit16_readings.md')) else None
    if not (rows and txt):
        return
    sets = [('vit32-in21k-cls', 'ViT-B/32, CLS'), ('vit32-in21k-mean', 'ViT-B/32, mean patch'), ('vit16-in21k-cls', 'ViT-B/16, CLS'), ('vit16-in21k-mean', 'ViT-B/16, mean patch')]
    qs = sorted({int(r['q']) for r in rows})
    L = ['\\toprule', hdr(['\\textbf{Encoder variant}'] + [f'$q={q}$' if i == 0 else str(q) for i, q in enumerate(qs)] + ['\\textbf{mean}']), '\\midrule']
    facts = []
    for key, name in sets:
        rr = {int(r['q']): r for r in rows if r['set'] == key}
        cells, vals = [], []
        for q in qs:
            r = rr[q]
            d = fl(r['delta_rbf'])
            st = 'sw' if fl(r['holm_better']) < 0.05 else ('sl' if fl(r['holm_worse']) < 0.05 else status(d, None))
            if abs(d) < 5e-4:
                st = 't'
            cells.append(cell(d3(d), st))
            vals.append(d)
        m = sum(vals) / len(vals)
        L.append(' & '.join([name] + cells + [d3(m)]) + ' \\\\')
        facts.append(f'{key} mean {m:+.4f} min {min(vals):+.3f} max {max(vals):+.3f}')
    L.append('\\bottomrule')
    import re
    rd2 = {}
    for m in re.finditer(r'Reading 2 \((vit\d\d)\).*?mean over seeds ([+-][\d.]+), 95 percent bootstrap interval \[([+-][\d.]+), ([+-][\d.]+)\]', txt):
        rd2[m.group(1)] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
    rd3 = {}
    for m in re.finditer(r'Reading 3 \((cls|mean)\).*?mean over seeds ([+-][\d.]+), 95 percent bootstrap interval \[([+-][\d.]+), ([+-][\d.]+)\]', txt):
        rd3[m.group(1)] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
    assert len(rd2) == 2 and len(rd3) == 2, (rd2, rd3)
    def iv(t):
        return f'{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]'.replace('-', '$-$')
    FACTS.append('Pooling and patch size: ' + '; '.join(facts) + f'; pooling vit32 {rd2["vit32"]}, vit16 {rd2["vit16"]}; patch cls {rd3["cls"]}, mean {rd3["mean"]}')
    write('pooling_patch', ['results/2026-11_extract/ (vit16_cells.csv, vit16_readings.md)'],
          'Pooling and patch size at every qubit count: test F$_1$ of the quantum kernel SVM minus the class-balanced RBF SVM (mean over ten seeds) for ViT-B/32 and ViT-B/16 (in21k) with the CLS token or the mean of the patch tokens, 2 to 16 qubits (MIMIC-CXR embeddings, insurance label).',
          'pooling_patch', 'l' + 'r' * (len(qs) + 1), '\n'.join(L),
          legend=('Green: quantum kernel ahead, red: behind, no shading: within 0.0005; no cell is significant after Holm correction over the 44 cells, but that test needs all ten seeds to agree (the best cell has 9 of 10), so it has little power. '
                  f'Pooling (CLS minus mean patch, contrast averaged over $q$, 95 percent bootstrap interval over seeds): ViT-B/32 {iv(rd2["vit32"])}, ViT-B/16 {iv(rd2["vit16"])}. '
                  f'Patch size (ViT-B/16 minus ViT-B/32): CLS {iv(rd3["cls"])}, mean patch {iv(rd3["mean"])}. All four intervals lie inside $\\pm0.02$, the margin set in the protocol, which is 4 to 7 times the typical contrast; the widest bound is 0.013. Patch size is confounded with the extraction device (CPU against GPU) in 7 of 10 seeds, but re-extracting three seeds on the other device changes the contrast by at most 0.0025.'),
          font='\\footnotesize', tcs=2)


def non_medical():
    rows = rd('b01_cells.csv')
    if not rows:
        return
    def pick(model, q, planted, a, b):
        r = [x for x in rows if x['model'] == model and int(x['q']) == q and x['planted'] == planted and x['a'] == a and x['b'] == b]
        return r[0] if r else None
    def one(r, planted=False, interval=True):
        if r is None:
            return '--'
        d, lo, hi = fl(r['mean']), fl(r['lo90']), fl(r['hi90'])
        if planted:
            st = 'sw' if lo > 0 else status(d, None)
        else:
            st = 'sw' if fl(r['holm_better']) < 0.05 and d > 0 else ('sl' if fl(r['holm_worse']) < 0.05 and d < 0 else status(d, None))
        if abs(d) < 5e-4:
            st = 't'
        return cell(f'{d3(d)} {ci(lo, hi)}' if interval else d3(d), st)
    cols = [('fid_cv', 'rbf_cv'), ('pqk_cv', 'rbf_cv'), ('HB_avg', 'C7t_avg'), ('HB_alignf', 'C7t_alignf')]
    L = ['\\toprule', hdr(['\\textbf{Data set}', '$q$', '\\shortstack{Fidelity\\\\$-$ RBF}', '\\shortstack{Projected\\\\$-$ RBF}', '\\shortstack{Hybrid (average)\\\\$-$ matched classical}', '\\shortstack{Hybrid (alignment)\\\\$-$ matched classical}', '\\shortstack{Planted signal:\\\\projected $-$ RBF}']), '\\midrule']
    names = {'dyrk1a': 'DYRK1A molecules', 'fmnist_coat_pullover': 'Fashion-MNIST coat/pullover'}
    facts = []
    for model in ('dyrk1a', 'fmnist_coat_pullover'):
        for q in (4, 8, 12, 64):
            cs = [one(pick(model, q, 'none', a, b), interval=False) for a, b in cols]
            pl = one(pick(model, q, 'pqk', 'pqk_cv', 'rbf_cv'), planted=True) if q in (8, 64) else '--'
            L.append(' & '.join([names[model] if q == 4 else '', str(q)] + cs + [pl]) + ' \\\\')
            facts.append(f'{model} q{q}: ' + ' '.join(f"{fl(pick(model, q, 'none', a, b)['mean']):+.4f}" for a, b in cols))
        if model == 'dyrk1a':
            L.append('\\midrule')
    L.append('\\bottomrule')
    FACTS.append('Non-medical: ' + '; '.join(facts))
    write('non_medical', ['results/2026-11_method_hybrid_kernels_pqk/ (b01_cells.csv, README_B01.md)'],
          'The tuned, bandwidth-matched and hybrid comparisons on public non-medical data: difference in test AUC (mean over 100 seeds; the planted-signal column also gives the 90\\% interval) of the tuned fidelity kernel and of the tuned projected kernel against the tuned RBF, and of the two hybrid sets (average and alignment rules) against the matched classical set; last column: labels planted from the projected kernel (10 percent flipped), the positive control.',
          'non_medical', 'llrrrrr', '\n'.join(L),
          legend=('Green: ahead and significant after Holm correction over 80 cells (the planted column: interval above zero), red: behind and significant, light shades: sign only, no shading: within 0.0005. One cell is ahead by the pre-specified rule: the average hybrid set at 64 qubits on Fashion-MNIST ($+0.003$, while CKA selection is no longer ahead at $+0.001$, the latter not shown), but only because its matched classical set is weak: against the tuned RBF itself it is $-0.003$. '
                  'The planted signal is detected in all four cells. The 100 seeds of one data set overlap (re-splits of 1,036 molecules, draws from a pool of 14,000 images), so the intervals are optimistic (on DYRK1A, correcting for the overlap widens the bounds of the projected-kernel contrast to 0.013 to 0.021).'),
          font='\\footnotesize', tcs=6)


def state_vector():
    rows = rd('r7d_summary_a100.csv')
    if not rows:
        return
    pa = {}
    for r in rows:
        if r['pair'] == 'a' and fl(r['per_pair_s']) is not None:
            pa[(r['method'], int(r['q']))] = fl(r['per_pair_s'])
    def g(m, q):
        return pa.get((m, q))
    def ms(v):
        return '--' if v is None else (f'{v * 1e3:.1f}' if v * 1e3 < 100 else f'{v * 1e3:,.0f}')
    def sec(v):
        return '--' if v is None else (f'{v:.3f}' if v < 1 else f'{v:.1f}')
    def fac(a, b):
        if a is None or b is None:
            return '--', None
        x = a / b
        txt = f'{x:.2f}' if x < 10 else (f'{x:.0f}' if x < 1000 else f'{x:,.0f}')
        return txt, ('w' if x > 1 else 'l')
    qs = [16, 20, 24, 26, 28, 30, 128, 256]
    L = ['\\toprule', hdr(['$q$', 'cuTensorNet, ms', 'Aer CPU, s', 'Aer GPU, s', 'Own state vector (Gram), ms', 'opt\\_einsum GPU, ms', 'opt\\_einsum CPU, ms', 'Speed-up over Aer CPU', 'over own state vector', 'over opt\\_einsum CPU']), '\\midrule']
    facts = []
    for q in qs:
        tn = g('tn_cutn', q)
        f1, s1 = fac(g('aer_cpu', q), tn)
        f2_, s2 = fac(g('sv_cupy', q), tn)
        f3_, s3 = fac(g('oe_cpu', q), tn)
        L.append(' & '.join([str(q), ms(tn), sec(g('aer_cpu', q)), sec(g('aer_gpu', q)), ms(g('sv_cupy', q)), ms(g('oe_gpu', q)), ms(g('oe_cpu', q)), cell(f1, s1), cell(f2_, s2), cell(f3_, s3)]) + ' \\\\')
        facts.append(f'q{q}: tn {ms(tn)} ms, aer_cpu {sec(g("aer_cpu", q))} s, sv {ms(g("sv_cupy", q))} ms, oe_cpu {ms(g("oe_cpu", q))} ms; factors {f1} / {f2_} / {f3_}')
    L.append('\\bottomrule')
    FACTS.append('State vector: ' + '; '.join(facts))
    write('state_vector', ['results/2026-11_method_mpi_scaling/ (r7d_summary_a100.csv; one kernel entry of their circuit on an A100 80GB PCIe, the same pair for every method)'],
          'The speed-up claim of \\citet{chen2025cutn} against state-vector and CPU simulators: time of one kernel entry of their circuit (synthetic data, one pair, A100) for the cuTensorNet contraction (path search excluded), Qiskit Aer on the CPU and on the GPU (their per-pair accounting, transpile plus run), our own state vector on the GPU (the cost of one pair in a Gram matrix of 1,000 points, one state per point), and opt\\_einsum on the GPU and on the CPU, with the speed-up of the tensor network.',
          'state_vector', 'rrrrrrrrrr', '\n'.join(L),
          legend=('Green: the tensor network is faster, red: slower. All six methods give the same entry to 5e-15. The state vector stops at 30 qubits (16 GB per state); the tensor network and opt\\_einsum ran to 256. cusvaer of the cuQuantum Appliance is not installed: Aer is a stand-in for their state-vector baseline, and the CPU opt\\_einsum rows are our patch of their script. '
                  'The Aer time includes the transpile (25 to 43 ms per pair), which is why the factor at 20 qubits is large; against an optimised state vector the tensor network is slower below about 25 qubits. The run was repeated on H200, H100 and L40S with the same crossover (25 to 26 qubits); on the 48 GB L40S the state vector runs out of memory at 30 qubits.'),
          font='\\footnotesize', tcs=3)


# ============================================================================= tables added on 12 Nov 2026
# Every function below reads tracked aggregate files only (through data/, see data/MANIFEST.csv) and is
# guarded: when a data file is not there yet the table is skipped and listed in tables/build_status.csv.
import json, traceback

NEW_TABLES = []
ENCN = {'medsiglip-v2': 'MedSigLIP v2', 'medsiglip': 'MedSigLIP', 'medsiglip-448': 'MedSigLIP', 'medsiglip-448-v2': 'MedSigLIP v2',
        'rad-dino': 'RAD-DINO', 'vit-b32-timm': 'ViT-B/32 (timm)', 'vit-patch32-cls': 'ViT-B/32 (CLS)', 'pub': 'public data',
        'vjepa2-vitl': 'V-JEPA 2 ViT-L', 'vjepa2.1-vitl-mimic-pt-100': 'V-JEPA 2.1 ViT-L (MIMIC)'}
LABN = {'ins': 'Insurance', 'pe': 'Pleural effusion', 'sd': 'Support devices', 'gender': 'Sex', 'adult': 'Adult',
        'covtype_c2': 'Covertype (class 2)', 'higgs': 'HIGGS', 'mnist_parity': 'MNIST parity', 'fmnist_parity': 'Fashion-MNIST parity'}
ARMN = {'qsvm_bal': 'QSVM', 'qsvm_unbal': 'QSVM (unweighted)', 'qsvm_bal_b0.25': 'QSVM ($\\beta=1/4$)', 'svm_rbf_bal': 'class-weighted RBF',
        'svm_rbf_cv': 'tuned RBF', 'svm_linear_bal': 'class-weighted linear', 'svm_linear_unbal': 'unweighted linear',
        'linear_bal': 'class-weighted linear', 'rbf_bal': 'class-weighted RBF', 'rbf_cv': 'tuned RBF'}


def enc(x):
    return ENCN.get(x, esc(str(x)))


def lab(x):
    return LABN.get(x, esc(str(x)))


def tb(x):
    return str(x).strip() in ('True', 'true', '1', '1.0')


def dn(x, n=4):
    if x is None:
        return '--'
    if abs(x) < 0.5 * 10 ** (-n):
        return f'{0:.{n}f}'
    return ('+' if x > 0 else '$-$') + f'{abs(x):.{n}f}'


def cin(lo, hi, n=4):
    if lo is None or hi is None:
        return '--'
    return f'[{dn(lo, n)}, {dn(hi, n)}]'


def sci(x):
    if x is None:
        return '--'
    if x == 0:
        return '0'
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    return f'${m:.1f}\\times10^{{{e}}}$'


def yn(flag, good='w', bad='t', yes='yes', no='no'):
    return cell(yes, good) if flag else cell(no, bad)


def contrast_name(s):
    parts = s.split(' minus ')
    if len(parts) == 2 and parts[0] in ARMN and parts[1] in ARMN:
        return f'{ARMN[parts[0]]} $-$ {ARMN[parts[1]]}'
    return esc(s)


def table(*files):
    """Register a guarded table function: skipped when one of its data files is missing."""
    def deco(fn):
        def run():
            missing = [f for f in files if not os.path.exists(os.path.join(DATA, f))]
            if missing:
                STATUS.append((fn.__name__, 'SKIPPED', 'data not there yet: ' + ' '.join(missing)))
                return
            before = len(WRITTEN)
            try:
                fn()
                STATUS.append((fn.__name__, 'BUILT', ' '.join(WRITTEN[before:])))
            except Exception as e:                                  # a schema change must not stop the other tables
                traceback.print_exc()
                STATUS.append((fn.__name__, 'FAILED', repr(e)[:200]))
            _READ.clear()
        run.__name__ = fn.__name__
        NEW_TABLES.append(run)
        return run
    return deco


def tabular(head, rows):
    L = ['\\toprule'] + (head if isinstance(head, list) else [head]) + ['\\midrule']
    for r in rows:
        L.append(r if isinstance(r, str) else ' & '.join(r) + ' \\\\')
    if L[-1] == '\\midrule':
        L.pop()
    L.append('\\bottomrule')
    return '\n'.join(L)


# ----------------------------------------------------------------------------- bands with multiplicity control and hold-out
FAMN = {'A': 'unweighted linear SVM', 'B1': 'class-weighted linear SVM', 'B2': 'class-weighted RBF SVM', 'B3': 'tuned RBF SVM',
        'B4': 'class-weighted linear SVM, QSVM at $\\beta=1/4$', 'B5': 'class-weighted RBF SVM, QSVM at $\\beta=1/4$',
        'B6': 'tuned RBF SVM, QSVM at $\\beta=1/4$',
        'C-pca': 'best tuned classical, reduced features', 'C-full': 'best tuned classical, full embedding',
        'C-pooled': 'best tuned classical, both feature sets',
        'C-pca-oracle': 'best classical picked on the test set, reduced features',
        'C-full-oracle': 'best classical picked on the test set, full embedding',
        'C-pooled-oracle': 'best classical picked on the test set, both feature sets'}
VER = {'ahead': 'sw', 'behind': 'sl', 'not separated': 't'}
BANDS_LEGEND = ('Difference: test F$_1$ of the positive class, quantum kernel SVM minus comparator, mean over the cells (encoder and number of qubits) and seeds; '
                'interval: 90\\% two-level bootstrap (seeds and test rows grouped by patient); Holm $p$: sign-flip test on the seed means, Holm-adjusted within the band. '
                'Cells ahead and behind: number of cells with a two-sided sign-flip $p<0.05$ before the correction, and after the Holm correction over the cells of the family. '
                '$^{\\star}$ headline family of the band, pre-specified. The rows marked as picked on the test set give the classical side an advantage it cannot have in practice and are a bound, not a comparison. '
                'Green: quantum kernel ahead at family level, red: behind, no shading: no difference detected.')


def _bands_rows(counts, fam, hold=None, repl=None):
    F = {r['family']: r for r in fam}
    H = {r['family']: r for r in hold} if hold else {}
    R = {r['family']: r for r in repl} if repl else {}
    rows, prev, facts = [], None, []
    for c in counts:
        f = F[c['family']]
        if prev is not None and c['band'] != prev:
            rows.append('\\midrule')
        star = '$^{\\star}$' if tb(c['headline']) else ''
        r = [{'C-oracle': 'Band C, bound'}.get(c['band'], 'Band ' + esc(c['band'])) if c['band'] != prev else '', FAMN.get(c['family'], esc(c['family'])) + star, c['n_cells'],
             cell(d3(fl(f['mean_delta'])), VER.get(f['verdict'])), ci(fl(f['two_lo90']), fl(f['two_hi90'])), pf(fl(f['p_holm_band'])),
             f"{c['ahead_raw']} / {c['ahead_holm_family']}", f"{c['behind_raw']} / {c['behind_holm_family']}"]
        if hold:
            h, p = H.get(c['family']), R.get(c['family'])
            if h and p:
                r += [cell(d3(fl(h['mean_delta'])), VER.get(h['verdict'])), ci(fl(h['two_lo90']), fl(h['two_hi90'])), pf(fl(h['p_holm_band'])),
                      f"{p['holm_verdict_agree']} of {p['n_cells']}", yn(tb(p['replicates']), good='w', bad='l')]
            else:
                r += ['--'] * 5
        rows.append(r)
        facts.append(f"{c['family']}: mean {fl(f['mean_delta']):+.4f} result {f['verdict']} ahead raw/Holm {c['ahead_raw']}/{c['ahead_holm_family']} behind {c['behind_raw']}/{c['behind_holm_family']}"
                     + (f" hold-out {fl(H[c['family']]['mean_delta']):+.4f} {H[c['family']]['verdict']} replicates {R[c['family']]['replicates']}" if hold and c['family'] in H and c['family'] in R else ''))
        prev = c['band']
    return rows, facts


@table('xh_counts.csv', 'xh_family.csv')
def bands_holm():
    """The three bands on the two seed sets in one table: seeds 0 to 9 on the left, the further subsets on the right.
    (Until 14 Nov 2026 these were two tables, tab_bands_holm and tab_bands_holm_holdout, with the same rows.)"""
    counts, fam = rd('xh_counts.csv'), rd('xh_family.csv')
    hold, repl = rd('xo_family.csv'), rd('xo_replication.csv')
    both = bool(hold and repl)
    rows, facts = _bands_rows(counts, fam, hold if both else None, repl if both else None)
    FACTS.append('Bands with Holm' + (' and hold-out' if both else '') + ': ' + '; '.join(facts))
    if not both:
        head = [hdr(['\\textbf{Band}', '\\textbf{Comparator}', 'Cells', 'Difference', '90\\% interval', 'Holm $p$', 'Cells ahead', 'Cells behind'])]
        write('bands_holm', [],
              'The three comparison bands with multiplicity control, seeds 0 to 9: family-level difference in test F$_1$ (quantum kernel SVM minus comparator), its interval, the Holm-adjusted $p$ value, and the number of cells ahead and behind before and after the Holm correction (raw / adjusted).',
              'bands_holm', 'llr' + 'rcrcc', tabular(head, [r if isinstance(r, str) else r[:8] for r in rows]),
              legend=BANDS_LEGEND, font='\\footnotesize', tcs=3)
        return
    head = [' & & & \\multicolumn{5}{c}{Seeds 0 to 9} & \\multicolumn{5}{c}{Further subsets, seeds 10 to 19} \\\\',
            '\\cmidrule(lr){4-8}\\cmidrule(lr){9-13}',
            hdr(['\\textbf{Band}', '\\textbf{Comparator}', 'Cells', 'Diff.', '90\\% interval', 'Holm $p$', 'Ahead', 'Behind',
                 'Diff.', '90\\% interval', 'Holm $p$', 'Equal', 'Agree'])]
    rule = ('Further subsets: the same difference, interval and Holm $p$ on the ten further subsets; Equal: number of cells whose result after correction equals that on seeds 0 to 9; '
            'Agree: whether the family meets the pre-specified agreement rule on the further subsets (the cell results after correction agree in at least 27 of 33 cells, 10 of 12 in Band C, with no reversal, and the family result is the same). ')
    mark = 'Green: quantum kernel ahead at family level'
    assert mark in BANDS_LEGEND
    write('bands_holm', [],
          'The three bands with multiplicity control. Seeds 0 to 9: family-level difference in test F$_1$ (quantum kernel SVM minus comparator), its interval, the Holm-adjusted $p$ value and the cells ahead and behind (raw / adjusted). '
          'Seeds 10 to 19: the further subsets, with the cells of the same result and the family result by the pre-specified rule.',
          'bands_holm', 'llr' + 'rcrcc' + 'rcrcc', tabular(head, rows),
          legend=BANDS_LEGEND.replace('Cells ahead and behind:', 'Ahead and behind:').replace(mark, rule + mark), font='\\footnotesize', tcs=3)


@table('xo_pooled20_counts.csv', 'xo_pooled20_family.csv')
def bands_pooled20():
    rows, facts = _bands_rows(rd('xo_pooled20_counts.csv'), rd('xo_pooled20_family.csv'))
    head = [hdr(['\\textbf{Band}', '\\textbf{Comparator}', 'Cells', 'Difference', '90\\% interval', 'Holm $p$', 'Cells ahead', 'Cells behind'])]
    FACTS.append('Bands, 20 seeds pooled: ' + '; '.join(facts))
    write('bands_pooled20', [],
          'The three comparison bands on all twenty seeds together (a secondary analysis; the two arms of ten seeds are the ones set in the protocol): family-level difference in test F$_1$, interval, Holm-adjusted $p$ value and cells ahead and behind (raw / adjusted).',
          'bands_pooled20', 'llrrcrcc', tabular(head, rows), legend=BANDS_LEGEND, font='\\footnotesize', tcs=3)


# ----------------------------------------------------------------------------- bands on random draws from the large pool
@table('xp_reading.csv', 'xp_comparison.csv')
def pool_bands():
    rd_, comp_ = rd('xp_reading.csv'), rd('xp_comparison.csv')
    sub = {'all_6000': 'all 6,000 test rows', 'absent_from_seed_files': 'test patients absent from the seed files'}
    rows, facts = [], []
    for r in rd_:
        n = int(r['cells'])
        rows.append([esc(r['role']), 'training rows only' if r['prep'] == 'trainfit' else 'training and test rows', sub.get(r['subset'], esc(r['subset'])), f"{int(r['n_rows']):,}",
                     cell(f"{r['band_a_cells_matching']} of {n}", 'sw' if tb(r['band_a_reproduces']) else 'l'), f"{r['band_a_sig_positive_cells']} of {n}",
                     cell(f"{r['band_b_cells_inside']} of {n}", 't' if tb(r['band_b_reproduces']) else 'l'), f3(fl(r['band_b_max_abs_delta'])), f3(fl(r['band_b_widest_bound']))])
        facts.append(f"{r['role']} {r['prep']} {r['subset']}: A {r['band_a_cells_matching']}/{n} reproduces {r['band_a_reproduces']}, B {r['band_b_cells_inside']}/{n} reproduces {r['band_b_reproduces']}")
    FACTS.append('Pool bands: ' + '; '.join(facts))
    n_all = max(int(r['n_rows']) for r in rd_)
    n_abs = min(int(r['n_rows']) for r in rd_)
    occ = n_all - n_abs
    write('pool_bands', [],
          'Bands A and B on random training draws from the 36,837-row pool with a fixed test set of 6,000 rows (two encoders, four qubit counts, twenty draws): cells in which Band A has the same result as on the 2,370-row subsets, and cells in which the Band B interval lies inside $\\pm0.03$ F$_1$.',
          'pool_bands', 'lllrccccc',
          tabular(hdr(['\\textbf{Analysis}', '\\textbf{Scaling fitted on}', '\\textbf{Test rows}', '$n$', '\\shortstack{Band A:\\\\same verdict}', '\\shortstack{Band A: ahead\\\\after Holm}', '\\shortstack{Band B:\\\\inside $\\pm0.03$}', '\\shortstack{Band B:\\\\largest $|$diff.$|$}', '\\shortstack{Band B:\\\\widest bound}']), rows),
          legend=f'Pre-specified rule: a band reproduces when at least 6 of the 8 cells agree. The test rows come from the same pool as the earlier subsets and {occ:,} of the {n_all:,} test patients ({100 * occ / n_all:.0f} percent) also occur in them, so this is a check on other training rows and a larger test set, not on new patients. Green: Band A reproduces (quantum kernel ahead of the unweighted linear SVM); no shading: Band B reproduces (tie).',
          font='\\footnotesize', tcs=3)
    P = [r for r in comp_ if r['role'] == 'primary' and r['subset'] == 'all_6000' and r['contrast'] in ('A', 'B')]
    keys = []
    for r in P:
        k = (r['encoder'], int(r['q']))
        if k not in keys:
            keys.append(k)
    rows, prev = [], None
    for e, q in keys:
        a = [r for r in P if r['encoder'] == e and int(r['q']) == q and r['contrast'] == 'A']
        b = [r for r in P if r['encoder'] == e and int(r['q']) == q and r['contrast'] == 'B']
        if not (a and b):
            continue
        a, b = a[0], b[0]
        if prev is not None and e != prev:
            rows.append('\\midrule')
        da, db = fl(a['delta_f1']), fl(b['delta_f1'])
        rows.append([enc(e) if e != prev else '', str(q), f3(fl(a['f1_a'])), f3(fl(a['f1_b'])), cell(d3(da), 'sw' if tb(a['sig_holm']) and da > 0 else ('sl' if tb(a['sig_holm']) else status(da, None))),
                     ci(fl(a['lo90_two_level']), fl(a['hi90_two_level'])), pf(fl(a['holm_p_two_level'])), d3(fl(a['ref_delta_f1'])),
                     f3(fl(b['f1_a'])), f3(fl(b['f1_b'])), cell(d3(db), 'sw' if tb(b['sig_holm']) and db > 0 else ('sl' if tb(b['sig_holm']) else 't')),
                     ci(fl(b['lo90_two_level']), fl(b['hi90_two_level']))])
        prev = e
    head = [' & & \\multicolumn{6}{c}{\\textbf{Band A, unweighted}} & \\multicolumn{4}{c}{\\textbf{Band B, class-weighted}} \\\\', '\\cmidrule(lr){3-8}\\cmidrule(lr){9-12}',
            hdr(['\\textbf{Encoder}', '$q$', 'QSVM', 'Linear', 'Diff.', '90\\% interval', 'Holm $p$', 'Diff. on 2,370 rows', 'QSVM', 'RBF', 'Diff.', '90\\% interval'])]
    write('pool_bands_cells', [],
          'Bands A and B per cell on the 36,837-row pool (primary analysis: scaling fitted on the training rows, all 6,000 test rows, twenty training draws of 1,896 rows): mean test F$_1$, the difference quantum kernel SVM minus comparator and its 90\\% two-level interval (draws and test rows).',
          'pool_bands_cells', 'lrrrrcrrrrrc', tabular(head, rows),
          legend='Band A: unweighted quantum kernel SVM against the unweighted linear SVM; Band B: class-weighted quantum kernel SVM against the class-weighted RBF SVM. Holm $p$: two-level bootstrap test, adjusted over the cells. Dark green: ahead after the correction; red: behind after the correction; no shading: no difference after the correction.',
          font='\\footnotesize', tcs=3)


# ----------------------------------------------------------------------------- scale, third version (clean embeddings, ten seeds)
@table('xs_paired_tests.csv', 'xs_threshold.csv')
def scale_v3():
    P = [r for r in rd('xs_paired_tests.csv') if r['contrast'].startswith('C2_primary') and r['metric'] == 'f1' and r['prep'] == 'train_only']
    T = {r['model']: r for r in rd('xs_threshold.csv') if r['prep'] == 'train_only'}
    models, qls = [], []
    for r in P:
        if r['model'] not in models:
            models.append(r['model'])
        if r['q_label'] not in qls:
            qls.append(r['q_label'])
    D = {(r['model'], r['q_label']): r for r in P}
    ALLP = rd('xs_paired_tests.csv')
    DA = {(r['model'], r['q_label']): r for r in ALLP if r['contrast'].startswith('C2_primary') and r['metric'] == 'auc' and r['prep'] == 'train_only'}
    DJ = {(r['model'], r['q_label']): r for r in ALLP if r['contrast'].startswith('S3_Qsel') and r['metric'] == 'f1' and r['prep'] == 'train_only'}

    def kind_of(v):
        return 'tie' if v.startswith('PARITY') else ('loss' if v == 'QUANTUM LOWER' else ('gain' if v == 'QUANTUM HIGHER' else 'not settled'))
    SYM = {'tie': ('eq.', 't'), 'loss': ('lower', 'sl'), 'gain': ('higher', 'sw'), 'not settled': ('n.s.', None)}
    cnt_a, cnt_j = collections.Counter(), collections.Counter()
    cnt = collections.Counter()
    per = {m: collections.Counter() for m in models}
    rows = []
    for ql in qls:
        row = ['full' if ql == 'full' else ql]
        for m in models:
            r = D.get((m, ql))
            sh = fl(T[m].get('share_q' + ql)) if m in T else None
            if r is None:
                row += ['--'] * 5
                continue
            d, v = fl(r['mean_diff']), r['verdict']
            kind = kind_of(v)
            cnt[kind] += 1
            per[m][kind] += 1
            st = {'tie': 't', 'loss': 'sl', 'gain': 'sw'}.get(kind) or ('l' if d < 0 else 'w')
            row += [('\\cellcolor{concgold}' if sh is not None and sh > 0.5 else '') + f3(sh), cell(d3(d), st), ci(fl(r['ci90_lo']), fl(r['ci90_hi']))]
            for DD, cc in ((DA, cnt_a), (DJ, cnt_j)):
                x = DD.get((m, ql))
                if x is None:
                    row.append('--')
                    continue
                k = kind_of(x['verdict'])
                cc[k] += 1
                row.append(cell(SYM[k][0], SYM[k][1]))
        rows.append(row)
    n = sum(cnt.values())
    margin = P[0]['margin']
    head = [' & ' + ' & '.join(f'\\multicolumn{{5}}{{c}}{{\\textbf{{{enc(m)}}}}}' for m in models) + ' \\\\',
            ''.join(f'\\cmidrule(lr){{{2 + 5 * i}-{6 + 5 * i}}}' for i in range(len(models))),
            '$q$ & ' + ' & '.join(['\\shortstack{Near-zero\\\\share (\\%)} & \\shortstack{Diff. F$_1$\\\\(points)} & 90\\% interval & AUC & \\shortstack{F$_1$,\\\\joint}'] * len(models)) + ' \\\\']
    summ = f"{cnt['gain']} gains, {cnt['tie']} ties, {cnt['loss']} losses and {cnt['not settled']} inconclusive in {n} cells"
    summ_a = f"{cnt_a['tie']} equivalent, {cnt_a['loss']} lower, {cnt_a['gain']} higher and {cnt_a['not settled']} inconclusive"
    summ_j = f"{cnt_j['tie']} equivalent, {cnt_j['loss']} lower, {cnt_j['gain']} higher and {cnt_j['not settled']} inconclusive"
    FACTS.append(f'Scale v3, AUC under the fixed rule: {summ_a}; F1 with the bandwidth tuned jointly: {summ_j}')
    FACTS.append(f'Scale v3 (primary contrast, F1, scaling on training rows, margin {margin}): {summ}; per encoder ' + '; '.join(f"{m}: " + ', '.join(f'{k} {v}' for k, v in sorted(per[m].items())) for m in models)
                 + '; first q with near-zero share above 0.5: ' + ', '.join(f"{m} {T[m]['q_hi_first_share_gt_0.5']}" for m in models if m in T))
    write('scale_v3', [],
          'Beyond 16 qubits, ten seeds: share of near-zero kernel entries at $\\beta=1$, and the quantum kernel SVM with the bandwidth rule $\\beta=1/\\sqrt{q/16}$ minus the tuned RBF SVM in test F$_1$ (90\\% interval), with the results of two further contrasts.',
          'scale_v3', 'l' + 'rrccc' * len(models), tabular(head, rows),
          legend=f'Embeddings re-extracted; $C$ of the quantum kernel SVM tuned; near-zero: off-diagonal training-kernel entries below $10^{{-3}}$. Further contrasts: test AUC under the same rule; test F$_1$ with the bandwidth tuned jointly. Exact fidelity kernel by matrix-product-state contraction; scaling and PCA fitted on the training rows only; full: one qubit per embedding dimension (1,152 for MedSigLIP, 768 for the other two). Result per cell by the rule fixed before the run (equivalence margin {margin} F$_1$, Holm-adjusted): unshaded: tie, dark red quantum kernel lower, dark green higher, light shades inconclusive at ten seeds (sign only). '
                 f'Summary: {summ}. Column AUC: result of the same contrast on test AUC under the same rule ({summ_a}). Column F$_1$, joint: result on test F$_1$ when the bandwidth and $C$ of the quantum kernel are chosen jointly by inner cross-validation and the RBF SVM searches a wider bandwidth grid, a secondary contrast ({summ_j}); eq.: equivalent within the margin, n.s.: inconclusive. Gold: more than half of the kernel entries are below $10^{{-3}}$ at $\\beta=1$ (concentrated regime). The 512-qubit cells are driven by one or two seeds with an F$_1$ near zero and by test angles outside the fitted range; they are not typical losses.',
          font='\\footnotesize', tcs=2)


# ----------------------------------------------------------------------------- further labels, second version (clean embeddings)
@table('lv2_pooled.csv')
def labels_v2():
    P = rd('lv2_pooled.csv')
    bases = []
    for r in P:
        if r['baseline'] not in bases:
            bases.append(r['baseline'])
    keys = []
    for r in P:
        k = (r['label'], r['model'])
        if k not in keys:
            keys.append(k)
    keys.sort(key=lambda k: k[0])
    ln = {'age_ge65': 'Age 65 or older', 'mortality': 'Mortality', 'race_nonwhite': 'Race recorded as other than white', 'sex_F': 'Sex', 'view_PA': 'View (PA against AP)'}
    D = {(r['label'], r['model'], r['baseline']): r for r in P}
    seeds = sorted({r['n_seeds'] for r in P})
    rows, prev, cnt = [], None, collections.Counter()
    for l, m in keys:
        row = [ln.get(l, esc(l.replace('_', ' '))) if l != prev else '', enc(m)]
        for b in bases:
            r = D.get((l, m, b))
            if r is None:
                row += ['--', '--', '--']
                continue
            d, v = fl(r['delta_f1_mean']), r['verdict_holm20']
            cnt[v] += 1
            row += [cell(d3(d), VER.get(v, 't')), ci(fl(r['ci_low_f1']), fl(r['ci_high_f1'])), pf(fl(r['p_holm_20']))]
        rows.append(row)
        prev = l
    head = [' & & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{\\textbf{{QSVM $-$ {ARMN.get(b, esc(b))}}}}}' for b in bases) + ' \\\\',
            ''.join(f'\\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}' for i in range(len(bases))),
            '\\textbf{Label} & \\textbf{Encoder} & ' + ' & '.join(['Diff. & 95\\% interval & Holm $p$'] * len(bases)) + ' \\\\']
    FACTS.append('Labels v2 (pooled over q): ' + ', '.join(f'{k} {v}' for k, v in sorted(cnt.items())) + f' of {sum(cnt.values())} contrasts')
    write('labels_v2', [],
          'Other labels on re-extracted embeddings: difference in test F$_1$ of the class-weighted quantum kernel SVM and the class-weighted classical SVMs for each label and encoder, mean over the qubit counts and seeds, with the bootstrap interval and the Holm-adjusted sign-flip $p$ value.',
          'labels_v2', 'll' + 'rcr' * len(bases), tabular(head, rows),
          legend=f'Seeds per contrast: {", ".join(seeds)}. Holm correction over all {len(P)} contrasts of the table. Green: quantum kernel ahead after the correction, red: behind, no shading: no difference detected. All three classifiers are untuned ($C=1$); each value is a mean over $q=4$, 8 and 16; the smallest attainable adjusted $p$ is 0.039.',
          font='\\footnotesize', tcs=3)


# ----------------------------------------------------------------------------- equivalence at four margins
@table('x4_paper_rows.csv')
def equivalence_x4():
    E = rd('x4_paper_rows.csv')
    margins = ['0.01', '0.02', '0.03', '0.05']
    rows, ties = [], collections.Counter()
    for r in E:
        row = [esc(r['label']), r['n_cells'], dn(fl(r['mean_diff'])), cin(fl(r['ci90_lo_regen']), fl(r['ci90_hi_regen'])), f"{fl(r['bound_regen']):.4f}"]
        for mg in margins:
            ok = tb(r['tie_rule4_' + mg])
            ties[mg] += ok
            row.append(yn(ok, good='t', bad='l') if mg != '0.05' else ('yes' if ok else 'no'))
        row.append(f"{r['n_holm_cons_0.02']} of {r['n_cells']}")
        rows.append(row)
    head = [' & & & & & \\multicolumn{3}{c}{\\textbf{Tie at margin}} & & \\\\', '\\cmidrule(lr){6-8}',
            hdr(['\\textbf{Comparison}', 'Cells', 'Mean diff.', '90\\% interval', 'Bound', '0.01', '0.02', '0.03', '\\shortstack{Within 0.05\\\\(reference)}', '\\shortstack{Cells tied\\\\at 0.02}'])]
    FACTS.append('Equivalence at four margins: rows tied ' + ', '.join(f'{ties[m]} of {len(E)} at {m}' for m in margins))
    write('equivalence_x4', [],
          'How tight are the ties, at four margins: mean paired difference (quantum kernel SVM minus classical model), its 90\\% interval, the smallest margin that contains the interval (bound), whether the comparison is a tie at each margin, and the number of single cells that are tied at 0.02 after the Holm correction.',
          'equivalence_x4', 'lrrcrccccc', tabular(head, rows),
          legend=f'A tie at a margin needs the 90\\% interval inside the margin and a seed-clustered equivalence test (two one-sided tests) below 0.05 after the Holm correction over the {len(E)} rows. The margins 0.01, 0.02 and 0.03 were set in the protocol; the widest margin (last column) was added afterwards and is shown for reference, without colour. '
                 f'Rows tied at the margins set in the protocol: ' + ', '.join(f'{ties[m]} at {m}' for m in margins[:3]) + f'. Further rows within 0.05 (added reference margin): {ties["0.05"] - ties["0.03"]}; they are not ties, and two of them are leads of the quantum kernel (class-balanced linear SVM on the public datasets, random forest; see the sign of the mean difference). No shading: tie; red: not a tie at that margin.',
          font='\\footnotesize', tcs=3)


# ----------------------------------------------------------------------------- one pooled estimate
@table('x12_pooled.csv', 'x12_mimic_summary.csv')
def pooled():
    P, M = rd('x12_pooled.csv'), rd('x12_mimic_summary.csv')
    keys = []
    for r in P:
        k = (r['comparator'], r['analysis'])
        if k not in keys:
            keys.append(k)
    D = {(r['comparator'], r['analysis'], r['variance']): r for r in P}
    rows, prev, facts = [], None, []
    for c, a in keys:
        nv, nb = D.get((c, a, 'naive')), D.get((c, a, 'nb'))
        if not (nv and nb):
            continue
        if nv['k'] != '10':        # only the ten datasets that share no data are pooled (Methods); MIMIC-CXR is summarised separately
            continue
        if prev is not None and c != prev:
            rows.append('\\midrule')
        inside = tb(nb['inside_0.02'])
        rows.append([esc(c) if c != prev else '', esc(nv['description'].replace('P1 plus', 'the ten datasets plus').replace('P2 plus', 'all of these plus')), nv['k'], cell(dn(fl(nv['mu'])), 't' if inside else None), cin(fl(nv['lo_hkm']), fl(nv['hi_hkm'])),
                     cin(fl(nb['lo_hkm']), fl(nb['hi_hkm'])), cin(fl(nv['unweighted_lo']), fl(nv['unweighted_hi'])), cin(fl(nb['pi_lo']), fl(nb['pi_hi'])), f"{100 * fl(nv['I2']):.0f}", yn(inside, good='t', bad='l')])
        facts.append(f"{c} {a} k={nv['k']}: {fl(nv['mu']):+.5f} corrected interval [{fl(nb['lo_hkm']):+.5f}, {fl(nb['hi_hkm']):+.5f}] {nb['reading']}")
        prev = c
    FACTS.append('Pooled difference: ' + '; '.join(facts))
    write('pooled', [],
          'One pooled difference across independent datasets (random-effects estimate, quantum kernel SVM minus RBF SVM, in units of the metric of each dataset): pooled mean, its 95 percent interval with the plain variance and with the variance corrected for overlapping training sets, the 95 percent prediction interval, the heterogeneity $I^2$, and whether the corrected interval lies inside $\\pm0.02$.',
          'pooled', 'llrrcccccc',
          tabular(hdr(['\\textbf{Comparator}', '\\textbf{Datasets}', '$k$', '\\shortstack{Pooled\\\\diff.}', '95\\% interval', '\\shortstack{95\\% interval,\\\\corrected}', '\\shortstack{Unweighted\\\\95\\% interval}', '\\shortstack{Prediction\\\\interval}', '$I^2$, \\%', '\\shortstack{Inside\\\\$\\pm0.02$}']), rows),
          legend='An analysis of saved per-seed results, no model was fitted. Only the ten datasets that share no data are pooled. The corrected variance is that of Nadeau and Bengio for resampled training sets. The unweighted interval is a $t$ interval over the ten dataset means; one dataset has zero variance between seeds, which narrows the weighted intervals. No shading: tie at the margin 0.02 set in the protocol.',
          font='\\footnotesize', tcs=3)
    rows, prev, facts = [], None, []
    for r in M:
        if r['metric'] != 'test_f1':
            continue
        if prev is not None and r['contrast'] != prev:
            rows.append('\\midrule')
        m = fl(r['mean'])
        in2 = tb(r['inside_0_02_nb'])
        rows.append([contrast_name(r['contrast']) if r['contrast'] != prev else '', 'all encoders' if r['cells'] == 'all' else enc(r['cells']), r['n_cells'],
                     cell(dn(m), 't' if in2 else ('l' if m < 0 else 'w')), cin(fl(r['lo95']), fl(r['hi95'])), cin(fl(r['lo95_nb']), fl(r['hi95_nb'])),
                     f"{r['n_seeds_positive']} of {r['n_seeds']}", yn(in2, good='t', bad='l')])
        if r['cells'] == 'all':
            facts.append(f"{r['contrast']}: {m:+.4f} [{fl(r['lo95']):+.4f}, {fl(r['hi95']):+.4f}] {r['reading']}")
        prev = r['contrast']
    FACTS.append('MIMIC-CXR summary over the 33 cells: ' + '; '.join(facts))
    write('pooled_mimic', [],
          'One summary of the class-weighted comparisons on MIMIC-CXR: mean difference in test F$_1$ over the cells (one value per seed, paired $t$ interval over the ten seeds), with the interval corrected for overlapping training sets and the number of seeds with a positive mean.',
          'pooled_mimic', 'llrrcccc',
          tabular(hdr(['\\textbf{Contrast}', '\\textbf{Cells}', '$n$', 'Mean diff.', '95\\% interval', '95\\% interval, corrected', 'Seeds above zero', 'Inside $\\pm0.02$']), rows),
          legend='Not a meta-analysis: the cells share images and seeds, so one value per seed is used. No shading: the corrected interval lies inside $\\pm0.02$.',
          font='\\footnotesize', tcs=3)


# ----------------------------------------------------------------------------- finite number of shots
@table('fs_r2.csv', 'fs_r1.csv')
def finite_shot():
    R2, R1 = rd('fs_r2.csv'), rd('fs_r1.csv')
    D = {(r['metric'], r['level']): r for r in R2}
    levels = ['exact'] + sorted([l for (m, l) in D if m == 'test_f1' and l.startswith('psd_')], key=lambda s: -int(s.split('_')[1]))
    rows, facts = [], []
    for l in levels:
        row = ['exact kernel' if l == 'exact' else f"{int(l.split('_')[1]):,}"]
        for met in ('test_f1', 'test_auc'):
            r = D.get((met, l))
            if r is None:
                row += ['--'] * 4
                continue
            nb, na = int(r['behind_holm']), int(r['ahead_holm'])
            row += [cell(d3(fl(r['mean_delta_over_cells'])), 'sl' if nb == int(r['n_cells']) else ('l' if nb else 't')), cell(str(nb), 'sl' if nb else 't'), cell(str(na), 'sw' if na else 't'), r['no_difference_holm']]
            facts.append(f"{met} {l}: mean {fl(r['mean_delta_over_cells']):+.4f}, behind {nb}, ahead {na}, no difference {r['no_difference_holm']} of {r['n_cells']}")
        rows.append(row)
    tol = {}
    for met in ('test_f1', 'test_auc'):
        c = collections.Counter(r['S_tol'] for r in R1 if r['metric'] == met and r['mode'] == 'psd')
        tol[met] = ', '.join(f"{int(float(k)):,} shots in {v}" if k.replace('.', '').isdigit() else f'{esc(k)} in {v}' for k, v in sorted(c.items(), key=lambda kv: -kv[1]))
    ncell = D[('test_f1', 'exact')]['n_cells']
    head = [' & \\multicolumn{4}{c}{\\textbf{Test F$_1$}} & \\multicolumn{4}{c}{\\textbf{Test AUC}} \\\\', '\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}',
            hdr(['\\textbf{Shots per entry}', 'Mean diff.', 'Behind', 'Ahead', 'No diff.', 'Mean diff.', 'Behind', 'Ahead', 'No diff.'])]
    FACTS.append('Finite shots (projected arm): ' + '; '.join(facts) + f"; shot tolerance F1: {tol['test_f1']}; AUC: {tol['test_auc']}")
    write('finite_shot', [],
          f'Sampling noise on an ideal device: the fidelity kernel estimated from a finite number of shots per entry against the tuned RBF SVM, over {ncell} cells, ten seeds and twenty sampling repeats: mean difference and the cells behind, ahead and without a detectable difference after the Holm correction.',
          'finite_shot', 'l' + 'rccc' * 2, tabular(head, rows),
          legend=f'Binomial sampling of every entry; the sampled training kernel is projected to the nearest positive semidefinite matrix. Cells: two encoders; 4, 8, 12, 16 and 64 qubits, 64 qubits also with the bandwidth rule. No device noise is modelled, only the shot noise of the overlap estimate. Smallest shot count from which the difference to the exact kernel stays inside the margin set in the protocol, by cell: F$_1$ {tol["test_f1"]} cells; AUC {tol["test_auc"]} cells. Red: cells behind the tuned RBF SVM; no shading: none.',
          font='\\footnotesize', tcs=3)


@table('fs_r3.csv')
def finite_shot_identity():
    R = rd('fs_r3.csv')
    models = []
    for r in R:
        if r['model'] not in models:
            models.append(r['model'])
    keys = []
    for r in R:
        k = (r['beta_name'], int(r['q']))
        if k not in keys:
            keys.append(k)
    D = {(r['model'], r['beta_name'], int(r['q'])): r for r in R}
    rows, prev = [], None
    for b, q in keys:
        if prev is not None and b != prev:
            rows.append('\\midrule')
        row = [('$\\beta=1$' if b == '1' else 'bandwidth rule') if b != prev else '', str(q)]
        for m in models:
            r = D.get((m, b, q))
            if r is None:
                row += ['--', '--']
                continue
            sh, s = fl(r['frac_below_1e-3']), fl(r['S_half_geomean'])
            row += [('\\cellcolor{concgold}' if sh > 0.5 else '') + f3(sh), f'{s:,.0f}' if s >= 100 else f'{s:.1f}']
        rows.append(row)
        prev = b
    head = [' & & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{\\textbf{{{enc(m)}}}}}' for m in models) + ' \\\\',
            ''.join(f'\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}' for i in range(len(models))),
            '\\textbf{Angle scale} & $q$ & ' + ' & '.join(['Near-zero share & Shots'] * len(models)) + ' \\\\']
    write('finite_shot_identity', [],
          'How many shots a concentrated kernel needs: share of off-diagonal training-kernel entries below $10^{-3}$, and the number of shots per entry at which half of the off-diagonal entries are sampled as nonzero (geometric mean over ten seeds), at $\\beta=1$ and with the bandwidth rule $\\beta=1/\\sqrt{q/16}$.',
          'finite_shot_identity', 'lr' + 'rr' * len(models), tabular(head, rows),
          legend='Kernel level only, no classifier. Below that number of shots most sampled off-diagonal entries are zero. Gold: more than half of the exact entries are below $10^{-3}$.',
          font='\\footnotesize', tcs=4)


# ----------------------------------------------------------------------------- where the quantum kernel is nominally ahead
def _leads(rows_in, keyf):
    G = collections.OrderedDict()
    for r in rows_in:
        g = G.setdefault(keyf(r), collections.Counter())
        g['families'] += 1
        for k in ('n_cells', 'nominally_ahead', 'ahead_raw_p_lt_0_05', 'ahead_after_holm', 'behind_after_holm'):
            g[k] += int(float(r[k]))
    return G


@table('fv_families.csv')
def quantum_leads():
    F = rd('fv_families.csv')
    cols = ['families', 'n_cells', 'nominally_ahead', 'ahead_raw_p_lt_0_05', 'ahead_after_holm', 'behind_after_holm']
    tot = collections.Counter()
    for g in _leads(F, lambda r: 0).values():
        tot.update(g)

    def line(name, g, bold=False):
        v = [f"{g[k]:,}" for k in cols]
        v[4] = cell(v[4], 'sw' if g['ahead_after_holm'] else 't')
        v[5] = cell(v[5], 'sl' if g['behind_after_holm'] else 't')
        return [name] + v
    head = hdr(['\\textbf{Comparator}', 'Families', 'Cells', '\\shortstack{Ahead on\\\\the mean}', '\\shortstack{Ahead,\\\\raw $p<0.05$}', '\\shortstack{Ahead\\\\after Holm}', '\\shortstack{Behind\\\\after Holm}'])
    G = _leads(F, lambda r: r['comparator_class'])
    rows = [line(esc(k[0].upper() + k[1:]), g) for k, g in G.items()] + ['\\midrule', line('\\textbf{All}', tot)]
    legend = ('Every saved contrast of a quantum kernel against a classical model was read from the aggregate result files; a family is one comparison of one experiment over its cells, and the Holm correction is applied inside each family to the original two-sided $p$ values. '
              'Untuned comparators run with default settings; an unweighted comparator has no class weights on an imbalanced label. Contrasts that store an interval and no $p$ value are counted as ahead on the mean only. '
              'Green: cells ahead after the correction; red: behind.')
    FACTS.append('Quantum leads in stored aggregates: ' + f"{tot['n_cells']} cells in {tot['families']} families, ahead on the mean {tot['nominally_ahead']}, raw p<0.05 {tot['ahead_raw_p_lt_0_05']}, ahead after Holm {tot['ahead_after_holm']}, behind after Holm {tot['behind_after_holm']}; by class "
                 + '; '.join(f"{k}: {g['ahead_after_holm']} ahead, {g['behind_after_holm']} behind of {g['n_cells']}" for k, g in G.items()))
    write('quantum_leads', [],
          'Where the quantum kernel is ahead in the census of the experiments up to 11 November 2026: its contrasts of a quantum kernel against a classical model, by the kind of comparator: number of cells in which the quantum kernel is ahead on the mean, ahead with an uncorrected $p<0.05$, and ahead or behind after the Holm correction inside each family.',
          'quantum_leads', 'lrrrrrr', tabular(head, rows), legend=legend, font='\\footnotesize', tcs=4)
    G2 = _leads(F, lambda r: (r['experiment'], r['comparator_class']))
    rows, prev = [], None
    for (e, c), g in G2.items():
        name = re.sub(r'\b(?:[BCL]\d+[a-z]?|S\d+)\s+', '', e).replace('(v1 folder)', '(original embedding files)')
        rows.append([esc(name[0].upper() + name[1:]) if e != prev else ''] + line(esc(c), g))
        prev = e
    write('quantum_leads_experiments', [],
          'Where the quantum kernel is ahead, by experiment and kind of comparator: cells ahead on the mean, ahead with an uncorrected $p<0.05$, and ahead or behind after the Holm correction inside each family.',
          'quantum_leads_experiments', 'llrrrrrr', tabular(hdr(['\\textbf{Experiment}'] + head[:-3].split(' & ')), rows), legend=legend, font='\\scriptsize', tcs=3)


@table('fv_engineering.csv')
def engineering_leads():
    E = rd('fv_engineering.csv')
    gp = {'a100': 'A100', 'h200': 'H200', 'h100': 'H100', 'l40s': 'L40S'}
    bm = {'aer_cpu': 'Qiskit Aer, CPU', 'aer_gpu': 'Qiskit Aer, GPU', 'oe_cpu': 'opt\\_einsum, CPU', 'oe_gpu': 'opt\\_einsum, GPU', 'sv_cupy': 'own state vector, GPU'}
    rows, prev = [], None
    for r in E:
        if prev is not None and r['gpu'] != prev:
            rows.append('\\midrule')
        x = fl(r['time_ratio_baseline_over_tensor_network_at_largest_q'])
        rows.append([gp.get(r['gpu'], esc(r['gpu'])) if r['gpu'] != prev else '', bm.get(r['baseline_method'], esc(r['baseline_method'])), r['crossover_q_tensor_network_faster_from'],
                     r['largest_q_baseline_completed'], r['largest_q_both_ran'], cell(f'{x:,.0f}' if x >= 100 else f'{x:.1f}', 'w' if x > 1 else 'l')])
        prev = r['gpu']
    write('engineering_leads', [],
          'Where the tensor-network simulation is ahead as an engineering matter: for one kernel entry, the number of qubits from which the cuTensorNet contraction is faster than each baseline, the largest size each baseline completed, and the time ratio (baseline over tensor network) at the largest size both ran.',
          'engineering_leads', 'llrrrr',
          tabular(hdr(['\\textbf{GPU}', '\\textbf{Baseline}', 'Faster from $q$', 'Largest $q$ of the baseline', 'Largest $q$ of both', 'Time ratio there']), rows),
          legend='This is a speed advantage of one classical simulation method over others, not a learning advantage of the quantum kernel. Green: the tensor network is faster.',
          font='\\footnotesize', tcs=4)


FMAPS = [('bsp_b1', 'BPS circuit, $\\beta=1$'), ('bsp_b0.5', 'BPS circuit, $\\beta=\\frac12$'), ('bsp_b0.25', 'BPS circuit, $\\beta=\\frac14$'),
         ('bsp_r2', 'BPS circuit, two blocks'), ('bsp_r3', 'BPS circuit, three blocks'), ('proj_bsp', 'Projected kernel of the BPS circuit'),
         ('zz_r1_b1', 'ZZ map, one block, $\\beta=1$'), ('zz_r1_b0.5', 'ZZ map, one block, $\\beta=\\frac12$'), ('zz_r2_b1', 'ZZ map, two blocks, $\\beta=1$'),
         ('zz_r2_b0.5', 'ZZ map, two blocks, $\\beta=\\frac12$'), ('hwe_r2_b1', 'Hardware-efficient map, two blocks, $\\beta=1$'), ('hwe_r2_b0.5', 'Hardware-efficient map, two blocks, $\\beta=\\frac12$')]


@table('fv_map_level.csv')
def favourable_regime():
    M = [r for r in rd('fv_map_level.csv') if r['label'] == 'huang' and r['quantum_arm'] == 'q_tuned' and r['metric'] == 'acc']
    comps = [('rbf_tuned', 'RBF'), ('lin_tuned', 'Linear'), ('bestpooled', 'Best')]
    sets = [s for s in ('s0-9', 's10-19') if any(r['seedset'] == s for r in M)]
    encs = []
    for r in M:
        if r['model'] not in encs:
            encs.append(r['model'])
    D = {(r['seedset'], r['model'], r['variant'], r['comparator']): r for r in M}
    known = [v for v, _ in FMAPS]
    maps = FMAPS + [(v, '\\texttt{' + esc(v) + '}') for v in sorted({r['variant'] for r in M}) if v not in known]
    rows, allwin = [], {s: [] for s in sets}
    for v, name in maps:
        row = [name]
        for s in sets:
            wins = 0
            for e in encs:
                for c, _ in comps:
                    r = D.get((s, e, v, c))
                    if r is None:
                        row.append('--')
                        continue
                    fav, unf = tb(r['favourable']), tb(r['unfavourable'])
                    wins += fav
                    d = fl(r['delta_mean'])
                    row.append(cell(d3(d), 'sw' if fav else ('sl' if unf else status(d, None))))
            if wins == len(encs) * len(comps):
                allwin[s].append(name)
        rows.append(row)
    nb = len(encs) * len(comps)
    head = [' & ' + ' & '.join(f'\\multicolumn{{{nb}}}{{c}}{{\\textbf{{Seeds {s[1:].replace("-", " to ")}}}}}' for s in sets) + ' \\\\',
            ''.join(f'\\cmidrule(lr){{{2 + nb * i}-{1 + nb * (i + 1)}}}' for i in range(len(sets))),
            ' & ' + ' & '.join(f'\\multicolumn{{{len(comps)}}}{{c}}{{{enc(e)}}}' for s in sets for e in encs) + ' \\\\',
            '\\textbf{Feature map} & ' + ' & '.join(n for s in sets for e in encs for _, n in comps) + ' \\\\']
    nf, nu = sum(tb(D[k]['favourable']) for k in D if k[0] in sets and k[3] in dict(comps)), sum(tb(D[k]['unfavourable']) for k in D if k[0] in sets and k[3] in dict(comps))
    paper = [D[k] for k in D if k[0] in sets and k[2] == 'bsp_b1' and k[3] in ('rbf_tuned', 'bestpooled')]
    FACTS.append('Favourable regime (engineered label, accuracy, tuned quantum arm): ahead of all three tuned comparators in both encoders: '
                 + '; '.join(f"seeds {s[1:]}: {' | '.join(allwin[s]) or 'none'}" for s in sets)
                 + f'; paper circuit against tuned RBF and best classical: ahead in {sum(tb(r["favourable"]) for r in paper)}, behind in {sum(tb(r["unfavourable"]) for r in paper)} of {len(paper)} contrasts; all shown contrasts: ahead {nf}, behind {nu}')
    write('favourable_regime', [],
          'A regime built to favour the quantum kernel: labels constructed from the geometry of each quantum kernel (not a clinical task), twelve feature maps, two encoders, held-out test rows: difference in test accuracy between the tuned quantum kernel SVM and the tuned RBF SVM, the tuned linear SVM and the best tuned classical model, mean over 4, 6, 8, 11 and 16 qubits, for the primary seeds and for the further seeds (10 to 19).',
          'favourable_regime', 'l' + 'r' * (nb * len(sets)), tabular(head, rows),
          legend='Dark green: quantum kernel ahead after the Holm correction over the twelve feature maps of an encoder (exact paired sign-flip test over ten seeds); dark red: behind; light shades: sign only. '
                 + ' '.join(f"Ahead of all three comparators in both encoders, seeds {s[1:].replace('-', ' to ')}: {'; '.join(allwin[s]) or 'no feature map'}." for s in sets)
                 + ' The label is built from the kernel that is then evaluated, so a lead here shows that such labels exist, not that they occur in clinical data.',
          font='\\footnotesize', tcs=2.5)


# ----------------------------------------------------------------------------- trained circuit, third version
@table('t07c_cells.csv')
def trained_circuit():
    T = rd('t07c_cells.csv')
    cn = {'ahead': 'sw', 'behind': 'sl', 'tied': 't'}
    done = [r for r in T if r['cls'] != 'missing']
    if not done:
        raise ValueError('every cell is still missing')
    words = {'fidT': 'trained', 'pqkT': 'trained', 'fidU': 'untrained', 'pqkU': 'untrained', 'fid_cv': 'tuned untrained kernel',
             'pqk_cv': 'tuned untrained kernel', 'rbf_cv': 'tuned RBF SVM'}

    def name(c):
        x, y = c.split(' minus ')
        return f'{words.get(x, esc(x))} minus {words.get(y, esc(y))}'
    cnt = collections.Counter()
    miss = len(T) - len(done)
    for pre, label, kind, cap in (('fid', 'trained_circuit', 'fidelity kernel', 'A trained circuit, fidelity kernel'),
                                  ('pqk', 'trained_circuit_2', 'projected kernel', 'A trained circuit, projected kernel')):
        rows, prev = [], None
        for r in done:
            if not r['contrast'].startswith(pre):
                continue
            if prev is not None and r['contrast'] != prev:
                rows.append('\\midrule')
            cnt[r['cls']] += 1
            rows.append([name(r['contrast']) if r['contrast'] != prev else '', enc(r['model']), r['cell'].replace('q', ''), r['n'], cell(dn(fl(r['mean'])), cn.get(r['cls'])),
                         cin(fl(r['lo']), fl(r['hi'])), pf(fl(r['p_holm']))])
            prev = r['contrast']
        write(label, [],
              cap + f': difference in test AUC between the {kind} of the trained circuit, of the untrained circuit, of the untrained circuit with tuned bandwidth, and the tuned RBF SVM, mean over the seeds with the 95 percent interval and the Holm-adjusted $p$ value.',
              label, 'llrrrcr',
              tabular(hdr(['\\textbf{Contrast}', '\\textbf{Encoder}', '$q$', 'Seeds', 'Mean diff.', '95\\% interval', 'Holm $p$']), rows),
              legend='Ahead needs a mean of at least $+0.002$, an interval above zero and a Holm-adjusted $p<0.05$ over the cells of the contrast; behind is defined in the same way. Green: ahead, red: behind, no shading: no difference detected (not an equivalence claim).'
                     + (f' {miss} cells had not finished when the table was built and are left out.' if miss else ''),
              font='\\footnotesize', tcs=3)
    FACTS.append('Trained circuit (third version): ' + ', '.join(f'{k} {v}' for k, v in sorted(cnt.items())) + f' of {len(done)} cells; {miss} cells not finished')


# ----------------------------------------------------------------------------- larger training sets: S5, S6, S7, S9 and the reruns
@table('s5_primary.csv')
def s5_scale():
    P = rd('s5_primary.csv')
    rows, prev, facts = [], None, []
    for r in P:
        if prev is not None and r['family'] != prev:
            rows.append('\\midrule')
        adv, eq = tb(r['advantage']), tb(r['equivalent'])
        rows.append([lab(r['label']), '' if r['encoder'] == 'pub' else enc(r['encoder']), r['q_chosen'], cell(dn(fl(r['gap_auc'])), 'sw' if adv else ('t' if eq else None)),
                     cin(fl(r['ci90_low']), fl(r['ci90_high'])), pf(fl(r['p_advantage_holm'])), pf(fl(r['p_equivalence_holm'])), yn(adv, good='sw', bad='t'), yn(eq, good='t', bad='l')])
        facts.append(f"{r['label']} {r['encoder']} q{r['q_chosen']}: {fl(r['gap_auc']):+.4f} advantage {r['advantage']} equivalent {r['equivalent']}")
        prev = r['family']
    FACTS.append(f"S5 primary: advantage in {sum(tb(r['advantage']) for r in P)} of {len(P)}, equivalent in {sum(tb(r['equivalent']) for r in P)} of {len(P)}; " + '; '.join(facts))
    write('s5_scale', [],
          'More training data, up to the full pool: difference in test AUC between the tuned quantum kernel SVM and the tuned RBF SVM at the largest training size (36,837 rows for the chest radiographs, fixed test set of 6,000 rows; the full training split for the public datasets), at the number of qubits chosen by cross-validation.',
          's5_scale', 'llrrcrrcc',
          tabular(hdr(['\\textbf{Label or dataset}', '\\textbf{Encoder}', '$q$', 'Diff. in AUC', '90\\% interval', 'Holm $p$, advantage', 'Holm $p$, equivalence', 'Advantage', 'Equivalent']), rows),
          legend='Advantage: the one-sided bootstrap test of a difference above $+0.005$ AUC, Holm-adjusted within the family (six medical and five public contrasts). Equivalent: the 90\\% interval inside $\\pm$\\ptsu{0.005}{0.5}{AUC}, likewise adjusted; the margin was set in the protocol. No shading: equivalent.',
          font='\\footnotesize', tcs=3)


@table('s6_verdict.csv')
def s6_coreset():
    V = rd('s6_verdict.csv')
    mn = {'gm_orig': 'GradMatch', 'un_orig': 'Uncertainty'}
    rows, prev = [], None
    for r in V:
        if prev is not None and r['method'] != prev:
            rows.append('\\midrule')
        hi, lo = int(r['cells_matter_higher']), int(r['cells_matter_lower'])
        rows.append([mn.get(r['method'], esc(r['method'])) if r['method'] != prev else '', f"{int(float(r['N'])):,}", r['cells'], cell(str(hi), 'sw' if hi else 't'), cell(str(lo), 'sl' if lo else 't'),
                     dn(fl(r['mean_diff'])), dn(fl(r['min_diff'])), dn(fl(r['max_diff']))])
        prev = r['method']
    FACTS.append('S6 coreset selection: cells where the choice of rows matters ' + str(sum(int(r['cells_matter_higher']) + int(r['cells_matter_lower']) for r in V)) + f" of {sum(int(r['cells']) for r in V)}")
    write('s6_coreset', [],
          'Does the choice of training rows matter? The original coreset selection code (GradMatch and Uncertainty coresets) rerun on RAD-DINO embeddings against random draws of the same size: change of the quantum-minus-tuned-RBF difference in test AUC (coreset minus random), over six cells (two encoders, 8, 12 and 16 qubits).',
          's6_coreset', 'lrrccrrr',
          tabular(hdr(['\\textbf{Selection}', '\\textbf{Training rows}', 'Cells', 'Cells higher', 'Cells lower', 'Mean change', 'Smallest', 'Largest']), rows),
          legend='The choice matters in a cell when the change exceeds 0.005 AUC in absolute value and its 90\\% interval excludes zero (set in the protocol). The statement is bounded: these are selections made by the original code on our embeddings and our reconstruction of the pool; the rows saved by the original study design were not reproduced (overlap at chance level), so nothing is claimed about those rows.',
          font='\\footnotesize', tcs=4)


S7_ITEMS = {'A_closes_gap_to_logreg': 'Insurance, full embedding: quantum kernel minus logistic regression',
            'A_beats_rbf_same_features': 'Insurance, full embedding: quantum kernel minus tuned RBF',
            'B_cov_advantage_q16': 'Covertype, 16 qubits: quantum kernel minus tuned RBF',
            'B_covwide_advantage_q16': 'Covertype, 16 qubits, wider grid',
            'B_covwide2_advantage_q16': 'Covertype, 16 qubits, widest grid',
            'C_echo_quantum_vs_rbf': 'Echocardiography: quantum kernel minus tuned RBF',
            'a_covertype_advantage_at_cv_q': 'Covertype, 20 draws, grids frozen by a pilot rule: quantum kernel minus tuned RBF',
            'b_echo_quantum_vs_rbf': 'Echocardiography, second-round grids ($C$ up to 1000): quantum kernel minus tuned RBF',
            'c_quantum_vs_best_classical': 'Insurance, full embedding, same tuning effort: quantum kernel exceeds the best classical model'}


def _reading_rows(R):
    rows, facts = [], []
    for r in R:
        val = fl(r.get('gap')) if fl(r.get('gap')) is not None else fl(r.get('diff'))
        lo, hi = fl(r.get('lo90')), fl(r.get('hi90'))
        if lo is not None and hi is not None:
            iv = cin(lo, hi)
        elif fl(r.get('lo90_two_level')) is not None:
            iv = 'lower bound ' + dn(fl(r['lo90_two_level']))
        else:
            iv = '--'
        flag = r.get('supported') if r.get('supported') not in (None, '') else r.get('matches')
        data = ', '.join(x for x in [lab(r['label']) if r.get('label') else '', enc(r['encoder']) if r.get('encoder') else ''] if x) or '--'
        rows.append([S7_ITEMS.get(r['item'], esc(r['item'])), data, dn(val), iv, yn(tb(flag), good='w', bad='t', yes='supported', no='not supported') if flag not in (None, '') else '--'])
        facts.append(f"{r['item']} {r.get('label', '')} {r.get('encoder', '')}: {val if val is None else format(val, '+.5f')} {flag}")
    return rows, facts


@table('s7_reading.csv')
def s7_followups():
    rows, facts = _reading_rows(rd('s7_reading.csv'))
    FACTS.append('S7 readings: ' + '; '.join(facts))
    write('s7_followups', [],
          'Richer inputs and other data at the full pool size: the outcomes set in the protocol, each with the difference in test AUC and its 90\\% interval. An outcome about an advantage is supported only when the interval lies above the margin.',
          's7_followups', 'llrcc',
          tabular(hdr(['\\textbf{Analysis}', '\\textbf{Label, encoder}', 'Diff. in AUC', '90\\% interval', 'Result']), rows),
          legend='First rows: the quantum kernel on the full embedding (no dimension reduction) closes the distance to logistic regression on the full embedding, and does not beat the RBF kernel on the same features. Green: supported; no shading: not supported.',
          font='\\footnotesize', tcs=4)


@table('s9_reading.csv', 's9_fairness.csv')
def s9_gaps():
    rows, facts = _reading_rows(rd('s9_reading.csv'))
    FACTS.append('S9 readings: ' + '; '.join(facts))
    write('s9_gaps', [],
          'The same questions in a second round (grids frozen beforehand by a pilot rule, twenty independent draws on Covertype): outcomes set in the protocol, difference in test AUC and its interval.',
          's9_gaps', 'llrcc',
          tabular(hdr(['\\textbf{Analysis}', '\\textbf{Label, encoder}', 'Diff. in AUC', '90\\% interval', 'Result']), rows),
          legend='Where only a lower bound is given it is the lower end of the 90\\% two-level interval (draws and test rows). Green: supported; no shading: not supported.',
          font='\\footnotesize', tcs=4)
    Fm = rd('s9_fairness.csv')
    bc = {'rbf_svm': 'RBF SVM', 'lr_balanced': 'logistic regression, class-weighted', 'lr_unweighted': 'logistic regression'}
    rows, facts = [], []
    for r in Fm:
        rows.append([enc(r['encoder']), f"{fl(r['auc_quantum_fair']):.4f}", f"{fl(r['auc_rbf_svm']):.4f}", f"{fl(r['auc_lr_balanced']):.4f}", f"{fl(r['auc_lr_unweighted']):.4f}",
                     bc.get(r['best_classical'], esc(r['best_classical'])), cell(dn(fl(r['diff']), 5), 't' if tb(r['matches']) else None), cin(fl(r['lo90']), fl(r['hi90']), 5),
                     yn(tb(r['matches']), good='t', bad='l'), yn(tb(r['exceeds']), good='sw', bad='t')])
        facts.append(f"{r['encoder']}: quantum {fl(r['auc_quantum_fair']):.4f}, best classical {r['best_classical']}, diff {fl(r['diff']):+.5f} [{fl(r['lo90']):+.5f}, {fl(r['hi90']):+.5f}], matches {r['matches']}, exceeds {r['exceeds']}")
    ov = ''
    p = os.path.join(DATA, 'f5_patient_overlap.json')
    if os.path.exists(p):
        J = json.load(open(p))
        ov = ' Patients: ' + '; '.join(f"{enc(k)} {v['train_rows']:,} training rows from {v['train_patients']:,} patients, {v['test_rows']:,} test rows from {v['test_patients']:,} patients, {v['test_train_patient_overlap_patients']} test patients in the training pool" for k, v in J.items()) + ', so folds grouped by patient would be the same folds.'
        FACTS.append('F5 patient overlap: ' + '; '.join(f"{k}: test patients in training {v['test_train_patient_overlap_patients']}, rows with a repeated patient {v['rows_with_repeated_patient']}" for k, v in J.items()))
    FACTS.append('S9 fairness: ' + '; '.join(facts))
    write('s9_fairness', [],
          'The full embedding with the same tuning effort on both sides (insurance label, 36,837 training rows, 6,000 test rows): test AUC of the tuned quantum kernel SVM, the tuned RBF SVM and logistic regression, and the difference to the best classical model with its 90\\% interval.',
          's9_fairness', 'lrrrrlrccc',
          tabular(hdr(['\\textbf{Encoder}', 'Quantum', 'RBF SVM', 'Logistic, weighted', 'Logistic', '\\textbf{Best classical}', 'Diff.', '90\\% interval', 'Within 0.5 points', 'Exceeds']), rows),
          legend='Within \\pts{0.005}{0.5}: the interval of the difference lies inside $\\pm$\\ptsu{0.005}{0.5}{AUC}; exceeds: its lower end is above zero. Interval over test rows grouped by patient.' + ov,
          font='\\footnotesize', tcs=3)


@table('s9r_compare_reading.csv', 's9r_compare_summary.json')
def s9_rerun():
    R = rd('s9r_compare_reading.csv')
    J = json.load(open(os.path.join(DATA, 's9r_compare_summary.json')))
    rows, same = [], 0
    for r in R:
        key = r['reading_row'].split('|')
        ok = tb(r['same_verdict'])
        same += ok
        v0 = fl(r.get('gap_S9')) if fl(r.get('gap_S9')) is not None else fl(r.get('diff_S9'))
        v1 = fl(r.get('gap_rerun')) if fl(r.get('gap_rerun')) is not None else fl(r.get('diff_rerun'))
        data = ', '.join(x for x in [lab(key[1]) if len(key) > 1 and key[1] else '', enc(key[2]) if len(key) > 2 and key[2] else ''] if x) or '--'
        rows.append([S7_ITEMS.get(key[0], esc(key[0])), data, dn(v0, 5), dn(v1, 5), yn(ok, good='t', bad='l', yes='same', no='differs') if tb(r['in_rerun']) else 'not rerun'])
    FACTS.append(f"S9 recomputation: same result in {same} of {len(R)} outcomes; tasks {J['tasks_compared']}, outside tolerance {J['tasks_test_auc_outside_tolerance']}, largest AUC difference {J['max_abs_test_auc_diff']}, CV cells {J['cv_cells_compared']}, hyperparameters {J['method_rows_same_hyper']}, largest per-row score difference {J['max_abs_per_row_score_diff']:.2e}")
    write('s9_rerun', [],
          'Recomputation of the second round from empty caches, with the same code, seeds, inputs and software environment on another GPU model: the difference in test AUC of each outcome as saved and as recomputed, and whether the result by the fixed rule is the same. This is a recomputation check, not an independent replication.',
          's9_rerun', 'llrrc',
          tabular(hdr(['\\textbf{Analysis}', '\\textbf{Label, encoder}', 'Original', 'Recomputed', 'Result']), rows),
          legend=f"Same result in {same} of {len(R)} outcomes. Of {J['tasks_compared']} tasks, {J['tasks_test_auc_outside_tolerance']} differ in test AUC by more than the tolerance of {J['tolerance_test_auc']} set in the protocol (largest absolute difference {J['max_abs_test_auc_diff']:g}); "
                 f"{J['cv_cells_compared']:,} inner cross-validation values have a largest difference of {J['max_abs_cv_cell_diff']:g}; the selected hyperparameters are the same in {J['method_rows_same_hyper']} method rows; the largest difference of a single decision value is {sci(J['max_abs_per_row_score_diff'])}. No shading: unchanged; red: changed.",
          font='\\footnotesize', tcs=4)


@table('f4_reading.csv', 'f4_edge_rates.csv')
def f4_echo():
    R = rd('f4_reading.csv')
    E = {r['method']: r for r in rd('f4_edge_rates.csv')}
    rows = []
    for r in R:
        eq = tb(r['equivalent'])
        rows.append([lab(r['label']), enc(r['encoder']), esc(str(r['d_star'])), f"{fl(r['auc_quantum']):.4f}", f"{fl(r['auc_rbf']):.4f}", cell(dn(fl(r['gap'])), 't' if eq else None),
                     cin(fl(r['lo90']), fl(r['hi90'])), yn(eq, good='t', bad='l'), dn(fl(r['gap_q_logreg'])), dn(fl(r['S9_gap']), 5)])
    neq = sum(tb(r['equivalent']) for r in R)

    def cnt(m, k):
        return int(round(fl(E[m][k]) * int(E[m]['n_tasks'])))
    nt = int(E['quantum_tuned']['n_tasks'])
    FACTS.append(f'F4 echo cohort: equivalent in {neq} of {len(R)} cells; C at the upper end quantum {cnt("quantum_tuned", "C_edge_top")} RBF {cnt("rbf_tuned", "C_edge_top")} of {nt}; bandwidth at an edge quantum {cnt("quantum_tuned", "bw_edge")} RBF {cnt("rbf_tuned", "bw_edge")}')
    write('f4_echo', [],
          'Echocardiography, third round, with wider grids: test AUC of the tuned quantum kernel SVM and the tuned RBF SVM at the full pool, their difference with its 90\\% interval (test rows grouped by patient), and the differences to logistic regression and to the RBF SVM on the capped grid of the second round.',
          'f4_echo', 'lllrrrccrr',
          tabular(hdr(['\\textbf{Label}', '\\textbf{Encoder}', 'Input dim.', 'Quantum', 'RBF', 'Diff.', '90\\% interval', 'Within 0.5 points', '\\shortstack{Diff. to\\\\logistic}', '\\shortstack{Diff., capped\\\\grid}']), rows),
          legend=f'Grids: regularisation of both kernels extended from 1000 to $10^6$, bandwidth by two smaller values; input dimension chosen by cross-validation. Within \\pts{{0.005}}{{0.5}}: the difference and its interval lie inside $\\pm$\\ptsu{{0.005}}{{0.5}}{{AUC}} ({neq} of {len(R)} cells). No interval excludes zero. Over the {nt} tasks of the round the selected $C$ is at the upper end of its grid in {cnt("quantum_tuned", "C_edge_top")} (quantum) and {cnt("rbf_tuned", "C_edge_top")} (RBF), and the selected bandwidth is the smallest of its grid in {cnt("quantum_tuned", "bw_edge")} and {cnt("rbf_tuned", "bw_edge")}; in the full-pool tasks neither is at an edge for either kernel. Same held-out patients as the two earlier rounds. No shading: equivalent.',
          font='\\footnotesize', tcs=3)


# ----------------------------------------------------------------------------- results of 12 Nov 2026: AUC beside F1, tuned quantum arm, census versions, widened grids
def _dci(d, lo, hi, n=3, verdict=None):
    # A cell that is ahead or behind must not print an interval bound of 0.000: one more decimal then.
    if verdict in ('ahead', 'behind') and (abs(lo) < 0.5 * 10 ** (-n) or abs(hi) < 0.5 * 10 ** (-n)):
        n += 1
    return f'{dn(d, n)} [{dn(lo, n)}, {dn(hi, n)}]'


MARK = {'ahead': '\\upmark', 'behind': '\\downmark'}
BA_ROWS = [('A', 'Band A', 'unweighted linear SVM\\,$\\star$'), ('A-rbf', '', 'unweighted RBF SVM\\,$\\dagger$'),
           ('B1', 'Band B', 'class-weighted linear SVM\\,$\\star$'), ('B2', '', 'class-weighted RBF SVM\\,$\\star$'), ('B3', '', 'tuned RBF SVM\\,$\\star$'),
           ('C-pca', 'Band C', 'best tuned classical, reduced features'), ('C-pooled', '', 'best of ten tuned classical\\,$\\star$')]
TQ_ROWS = [('D-b1', '\\multirow{4}{22mm}{\\raggedright Tuned quantum SVM}', 'untuned quantum SVM ($C=1$, $\\beta=1$)\\,$\\star$'), ('T-rbf', '', 'tuned RBF SVM\\,$\\star$'),
           ('T-pca', '', 'best tuned classical, reduced features'), ('T-pool', '', 'best of ten tuned classical\\,$\\star$')]


@table('ba_family.csv', 'tq_family.csv', 'tq_hold_family.csv')
def main_bands():
    for mets, tname in ((("f1",), "main_bands"), (("auc",), "main_bands_auc")):
        _main_bands_one(mets, tname)


def _main_bands_one(mets, tname):
    BA = {(r['arm'], r['metric'], r['family']): r for r in rd('ba_family.csv')}
    TQ = {}
    for arm, f in (('disc', 'tq_family.csv'), ('holdout', 'tq_hold_family.csv')):
        for r in rd(f):
            if r['prep'] == 'train_only':
                TQ[(arm, r['metric'], r['family'])] = r
    rows, facts = [], []
    for src, spec, ncol in ((BA, BA_ROWS, 'n_cells'), (TQ, TQ_ROWS, 'n_cells')):
        if rows:
            rows.append('\\midrule')
        prev = None
        for fam, band, name in spec:
            if band.startswith('Band') and prev is not None:
                rows.append('\\midrule')
            prev = fam
            row = [band, name]
            for metric in mets:
                for arm in ('disc', 'holdout'):
                    r = src[(arm, metric, fam)]
                    # a mark beside the colour, so that the verdict can be read without colour
                    qv, cv = fl(r.get('mean_quantum', r.get('mean_first'))), fl(r.get('mean_comparator', r.get('mean_second')))
                    lv = f'{qv:.3f}/{cv:.3f}: ' if qv is not None and cv is not None else ''      # the two levels beside their difference
                    row.append(lv + cell(_dci(fl(r['mean_delta']), fl(r['two_lo90']), fl(r['two_hi90']), verdict=r['verdict']) + MARK.get(r['verdict'], ''), VER.get(r['verdict'])))
                    facts.append(f"{fam} {metric} {arm}: {fl(r['mean_delta']):+.4f} [{fl(r['two_lo90']):+.4f}, {fl(r['two_hi90']):+.4f}] {r['verdict']}")
            rows.append(row)
    FACTS.append(f'Main band summary ({tname}, two seed sets): ' + '; '.join(facts))
    mname = 'F$_1$' if mets == ('f1',) else 'AUC'
    head = [f' & & \\multicolumn{{2}}{{c}}{{\\textbf{{Test {mname}}}: QSVM/comparator (\\%): difference (points) {{[}}90\\% interval{{]}}}} \\\\', '\\cmidrule(lr){3-4}',
            hdr(['', '\\textbf{Quantum SVM minus}', 'Seeds 0 to 9', 'Seeds 10 to 19'])]
    write(tname, [],
          'The matched comparison on the insurance label: quantum kernel SVM minus each comparator, family mean with its 90\\% two-level interval, by test ' + mname + ' on both seed sets. Bands A to C: quantum SVM not tuned; last block: tuned like its comparators.',
          tname, 'llcc', tabular(head, rows),
          legend='Family mean over the cells of encoder and number of qubits and over ten seeds; interval over seeds and test patients. Bands A to C: $C=1$; $\\beta=1$ in Bands A and B, $\\beta=1$ and $\\frac14$ in Band C. Last block: $C$ and the bandwidth of the quantum SVM tuned by the same inner cross-validation as the comparators. Green and \\upmark: quantum kernel ahead (Holm-adjusted sign-flip $p<0.05$ within the band and interval excluding zero); red and \\downmark: behind; no shading and no mark: no difference detected, which is not a claim of equivalence. In the first row of the last block both models are quantum: green there means that the tuned quantum SVM is above the untuned one. An interval bound that would round to 0.000 in a coloured cell is printed with four decimals. $\\star$ headline family, fixed before the run. $\\dagger$ descriptive contrast, added after results were seen. '
                 'Band A: no class weights on either side; Bands B and C and the last block: class weights on both sides. Bands A and B and the last block cover 33 cells (three encoders, eleven qubit counts), Band C 12 cells (two encoders); the comparator of the last row of Band C and of the last block is the best of ten tuned classical candidates on the reduced features and on the full embedding, selected by cross-validated F$_1$. '
                 'The AUC columns of Bands A to C apply the rule of the F$_1$ columns and were specified after the F$_1$ results were known. Bands A to C use the rescaling fitted on training and test rows, the last block the rescaling fitted on the training rows only. '
                 + 'With the rescaling fitted on the training rows the difference of the untuned quantum SVM to the tuned RBF SVM (third row of Band B) is $%s$ and $%s$ F$_1$ on the two seed sets (Appendix~\\ref{sec:preprocessing}).' % tuple(f"{fl(TQ[(a_, 'f1', 'U-rbf')]['mean_delta']):+.4f}" for a_ in ('disc', 'holdout')),
          font='\\footnotesize', tcs=2, stretch=1.18)


TQ_FAM = [('T-rbf', 'Tuned quantum SVM $-$ tuned RBF SVM$^{\\star}$'), ('T-pool', 'Tuned quantum SVM $-$ best of ten tuned classical$^{\\star}$'),
          ('D-b1', 'Tuned $-$ untuned quantum SVM ($C=1$, $\\beta=1$)$^{\\star}$'), ('T-pca', 'Tuned quantum SVM $-$ best of five tuned classical, reduced features'),
          ('T-full', 'Tuned quantum SVM $-$ best of five tuned classical, full embedding'), ('D-b025', 'Tuned $-$ untuned quantum SVM ($C=1$, $\\beta=1/4$)'),
          ('Tb-rbf', 'Tuned quantum SVM on its 20-point grid $-$ tuned RBF SVM'),
          ('U-rbf', 'Untuned quantum SVM ($\\beta=1$) $-$ tuned RBF SVM'), ('U-pool', 'Untuned quantum SVM ($\\beta=1$) $-$ best of ten tuned classical'),
          ('U025-rbf', 'Untuned quantum SVM ($\\beta=1/4$) $-$ tuned RBF SVM'), ('U025-pool', 'Untuned quantum SVM ($\\beta=1/4$) $-$ best of ten tuned classical')]


@table('tq_family.csv', 'tq_hold_family.csv', 'tq_pooled20_family.csv')
def bands_tuned():
    S = {}
    for arm, f in (('disc', 'tq_family.csv'), ('hold', 'tq_hold_family.csv'), ('pool', 'tq_pooled20_family.csv')):
        for r in rd(f):
            S[(arm, r['prep'], r['metric'], r['family'])] = r
    for metric, name, mname in (('f1', 'bands_tuned', 'F$_1$'), ('auc', 'bands_tuned_auc', 'AUC')):
        rows, facts = [], []
        for i, (fam, text) in enumerate(TQ_FAM):
            if i in (3, 7):
                rows.append('\\midrule')
            row = [text]
            for arm in ('disc', 'hold', 'pool'):
                r = S[(arm, 'train_only', metric, fam)]
                row += [cell(dn(fl(r['mean_delta'])), VER.get(r['verdict'])), cin(fl(r['two_lo90']), fl(r['two_hi90'])), pf(fl(r['p_holm']))]
                facts.append(f"{fam} {arm}: {fl(r['mean_delta']):+.4f} {r['verdict']}")
            rows.append(row)
        FACTS.append(f'Tuned quantum arm, {metric}, rescaling on training rows: ' + '; '.join(facts))
        head = [' & \\multicolumn{3}{c}{\\textbf{Seeds 0 to 9}} & \\multicolumn{3}{c}{\\textbf{Seeds 10 to 19}} & \\multicolumn{3}{c}{\\textbf{20 seeds (secondary)}} \\\\',
                '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}',
                hdr(['\\textbf{Contrast}'] + ['Diff.', '90\\% interval', 'Holm $p$'] * 3)]
        write(name, [],
              f'The band comparison with a tuned quantum arm, test {mname}' + (' (secondary metric)' if metric == 'auc' else '') + ': family-level difference over 33 cells (three encoders, eleven qubit counts), 90\\% two-level interval (seeds and test patients) and Holm-adjusted sign-flip $p$ value, on seeds 0 to 9, on seeds 10 to 19 (read after the first set was frozen) and on the 20 seeds together. All preprocessing fitted on the training rows.',
              name, 'l' + 'rcr' * 3, tabular(head, rows),
              legend='$^{\\star}$ headline family (Holm over the three headline families; the other families over ten). Tuned quantum SVM: $C$ and the bandwidth factor chosen by inner 5-fold cross-validated F$_1$ on a grid of 30 points (20 points, with the bandwidth grid extended once by a pre-specified rule); tuned RBF SVM: 20 points. '
                     'Best of ten: five tuned classical models on the reduced features and on the full embedding, selected by cross-validated F$_1$. Green: ahead; red: behind; no shading: no difference detected.',
              font='\\footnotesize', tcs=3)


WRAP.update({'bands_holm': {1: 0.2}, 'bands_tuned': {0: 0.26}, 'bands_tuned_auc': {0: 0.26}, 'census_versions': {0: 0.36}, 'main_bands': {1: 0.275}, 'main_bands_auc': {1: 0.275}, 's9_rerun': {0: 0.44, 1: 0.2}})


@table('ba_cells.csv')
def bands_auc_q():
    Cc = rd('ba_cells.csv')
    qs = sorted({int(r['q']) for r in Cc})

    def mq(arm, metric, fam, q, col):
        v = [fl(r[col]) for r in Cc if r['arm'] == arm and r['metric'] == metric and r['family'] == fam and int(r['q']) == q]
        return sum(v) / len(v) if v else None
    rows = []
    for q in qs:
        row = [str(q)]
        for arm in ('disc', 'holdout'):
            d = mq(arm, 'auc', 'A', q, 'delta_mean')
            row += [f3(mq(arm, 'auc', 'A', q, 'comparator_mean')), f3(mq(arm, 'auc', 'A', q, 'quantum_mean')), cell(d3(d), 'w' if d > 0.0005 else ('l' if d < -0.0005 else 't')),
                    f3(mq(arm, 'auc', 'B1', q, 'comparator_mean')), d3(mq(arm, 'f1', 'A', q, 'delta_mean'))]
        rows.append(row)
    head = [' & \\multicolumn{5}{c}{\\textbf{Seeds 0 to 9}} & \\multicolumn{5}{c}{\\textbf{Seeds 10 to 19}} \\\\', '\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}',
            '$q$ & ' + ' & '.join(['\\shortstack{Linear,\\\\unweighted} & \\shortstack{Quantum,\\\\unweighted} & \\shortstack{Diff.\\\\in AUC} & \\shortstack{Linear,\\\\weighted} & \\shortstack{Diff.\\\\in F$_1$}'] * 2) + ' \\\\']
    write('bands_auc_q', [],
          'Band A by the number of qubits: mean test AUC of the unweighted linear SVM and of the unweighted quantum kernel SVM (mean over three encoders and ten seeds), their difference, the test AUC of the class-weighted linear SVM on the same features, and the Band A difference in test F$_1$.',
          'bands_auc_q', 'r' + 'rrrrr' * 2, tabular(head, rows),
          legend='Light green: quantum kernel higher on the mean; light red: lower; no test per row. The AUC lead of the unweighted quantum kernel SVM is confined to few qubits, where the unweighted linear SVM ranks near chance; the class-weighted linear SVM ranks above the unweighted quantum kernel SVM at every number of qubits.',
          font='\\footnotesize', tcs=4)


@table('lc_versions.csv', 'lc_by_class.csv', 'lc_full_size_mimic.csv', 'lc_subsets.csv')
def census_versions():
    V = [r for r in rd('lc_versions.csv') if not r['version'].startswith('V3r')]
    names = [r['version'] for r in V]

    def block(R, keycol, key):
        out = []
        for v in names:
            x = [r for r in R if r['version'] == v and r[keycol] == key]
            out.append(x[0] if x else None)
        return out

    def line(text, rs, a, b, colour=True):
        row = [text]
        for r in rs:
            if r is None:
                row += ['--', '--', '--']
                continue
            na, nb = int(r[a]), int(r[b])
            row += [f"{int(r['contrasts']):,}", cell(f'{na:,}', 'sw' if na else 't') if colour else f'{na:,}', cell(f'{nb:,}', 'sl' if nb else 't') if colour else f'{nb:,}']
        return row
    rows = [line('All contrasts, on the mean', V, 'ahead_on_mean', 'behind_on_mean', False), line('All contrasts, uncorrected $p<0.05$', V, 'ahead_raw_p_lt_0_05', 'behind_raw_p_lt_0_05', False),
            line('\\textbf{All contrasts, after Holm}', V, 'ahead_after_holm', 'behind_after_holm'), '\\midrule']
    Bc = rd('lc_by_class.csv')
    for k, t in (('untuned, unweighted', 'Untuned comparator without class weights'), ('untuned', 'Other untuned comparators'), ('tuned or matched classical', 'Tuned or matched classical model'),
                 ('best tuned classical set', 'Best of a tuned classical set')):
        rows.append(line(t, block(Bc, 'comparator_class', k), 'ahead_after_holm', 'behind_after_holm'))
    rows.append('\\midrule')
    rows.append(line('Full-size MIMIC-CXR experiments, pure quantum kernel against tuned or best classical models', block(rd('lc_full_size_mimic.csv'), 'experiment', 'all five'), 'ahead_after_holm', 'behind_after_holm'))
    Sb = rd('lc_subsets.csv')
    for k, t in (('real labels, tuned, matched or best classical comparator, pure quantum kernel', 'Real labels, tuned, matched or best comparator, pure quantum kernel'),
                 ('real labels, tuned, matched or best classical comparator, hybrid kernel', 'Real labels, tuned, matched or best comparator, hybrid kernel'),
                 ('planted-signal controls, tuned or matched classical comparator', 'Control runs with a planted signal, tuned or matched comparator'),
                 ('MNIST and Fashion-MNIST, tuned comparator', 'MNIST and Fashion-MNIST, tuned comparator')):
        rows.append(line(t, block(Sb, 'subset', k), 'ahead_after_holm', 'behind_after_holm'))
    FACTS.append('Census versions: ' + '; '.join(f"{r['version'][:2]}: {r['contrasts']} contrasts, ahead/behind on the mean {r['ahead_on_mean']}/{r['behind_on_mean']}, raw {r['ahead_raw_p_lt_0_05']}/{r['behind_raw_p_lt_0_05']}, after Holm {r['ahead_after_holm']}/{r['behind_after_holm']}" for r in V))
    head = [' & \\multicolumn{3}{c}{\\textbf{All saved contrasts}} & \\multicolumn{3}{c}{\\textbf{\\shortstack{Without mis-scaled\\\\and mixed-weight}}} & \\multicolumn{3}{c}{\\textbf{Also without earlier files}} \\\\',
            '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}', hdr(['\\textbf{Subset}'] + ['$n$', 'Ahead', 'Behind'] * 3)]
    write('census_versions', [],
          'The census of the experiments up to 11 November 2026 in three nested subsets: all contrasts; without the contrasts of the mis-scaled kernel of the unmatched pipeline and the contrasts in which only one side has class weights; and also without the experiment run on the original embedding files. Number of contrasts and the number in which the quantum or hybrid kernel is ahead and behind.',
          'census_versions', 'l' + 'rrr' * 3, tabular(head, rows),
          legend='Unless the row says otherwise, ahead and behind are counted after the Holm correction inside each family. The versions are subsets of one saved table, chosen after the full count was known; they cover the experiments saved by 11 November 2026 and are a census, not a held-out confirmation. Green: contrasts ahead after the correction; red: behind.',
          font='\\footnotesize', tcs=3)


WG_MAPS = [('bsp_r2', 'Two repetitions'), ('bsp_r3', 'Three repetitions'), ('proj_bsp', 'Projected kernel'), ('zz_r2_b0.5', 'ZZ map, two repetitions, $\\beta=\\frac12$'),
           ('zz_r1_b0.5', 'ZZ map, one repetition, $\\beta=\\frac12$')]
WG_SETS = {'s0-9': '0 to 9', 's10-19': '10 to 19', 's0-19': '0 to 19'}


def _wg_rows(M, maps, sets, stage):
    D = {(r['seedset'], r['model'], r['variant'], r['comparator']): r for r in M if r['stage'] == stage and r['metric'] == 'acc'}
    rows, prev, facts = [], None, []
    for v, name in maps:
        if prev is not None:
            rows.append('\\midrule')
        for e in sorted({k[1] for k in D}):
            for s in sets:
                row = [name if prev != v else '', enc(e), WG_SETS[s]]
                prev = v
                for c in ('rbf_tuned', 'bestpooled'):
                    r = D[(s, e, v, c)]
                    d, p = fl(r['delta_mean']), fl(r['p_holm'])
                    do, po = fl(r['orig_delta_mean']), fl(r['orig_p_holm'])
                    st_o = 'sw' if (po < 0.05 and do > 0) else ('sl' if (po < 0.05 and do < 0) else 't')
                    st_w = 'sw' if (p < 0.05 and d > 0) else ('sl' if (p < 0.05 and d < 0) else 't')
                    row += [cell(d3(do), st_o), cell(d3(d), st_w), pf(p)]
                    facts.append(f"{v} {e} {s} {c}: original {do:+.4f} (p {po:.3f}), widened {d:+.4f} (p {p:.3f})")
                r = D[(s, e, v, 'lin_tuned')]
                row.append(d3(fl(r['delta_mean'])))
                rows.append(row)
    return rows, facts


@table('wg_map_level.csv', 'wg_edge_shares.csv', 'wg_decision.json', 'mlp_contrasts.csv')
def widegrid():
    M = rd('wg_map_level.csv')
    # lead after the two later comparator controls (last stage of the perceptron widening), named in the caption of the main table
    LC = {r['model']: fl(r['delta_mean']) for r in rd('mlp_contrasts.csv') if r['stage'] == 'stage 4' and r['seedset'] == 's0-19' and r['comparator'] == 'best_classical'}
    J = json.load(open(os.path.join(DATA, 'wg_decision.json')))
    stage = str(J['stage_used'])
    E = {(r['stage'], r['variant'], r['arm']): r for r in rd('wg_edge_shares.csv')}

    def pct(x):
        return f'{100 * fl(x):.1f}\\%'
    head = [' & & & \\multicolumn{3}{c}{\\textbf{Lead over the tuned RBF SVM}} & \\multicolumn{3}{c}{\\textbf{Lead over the best classical model}} & \\textbf{Tuned linear} \\\\',
            '\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\\cmidrule(lr){10-10}',
            hdr(['\\textbf{Feature map}', '\\textbf{Encoder}', 'Seeds', 'Original', 'Widened', 'Holm $p$', 'Original', 'Widened', 'Holm $p$', 'Widened'])]
    edge = lambda v: f"{pct(E[('0', v, 'rbf')]['share_any_edge'])} with the original grids and {pct(E[(stage, v, 'rbf')]['share_any_edge'])} with the widest"
    common = ('Difference in test accuracy, quantum kernel SVM minus comparator, mean over 4, 6, 8, 11 and 16 qubits and ten seeds (twenty for seeds 0 to 19). Original: the grids of the pre-specified run ($C$ from $10^{-2}$ to $10^{2}$, four RBF bandwidths). '
              'Widened: follow-up rerun with $C$ from $10^{-6}$ to $10^{6}$ for the quantum, RBF and linear SVMs and twelve RBF bandwidths; random forest, gradient boosting and the multilayer perceptron were not retuned. Holm $p$: exact sign-flip test, adjusted over the twelve feature maps of the pre-specified run, for the widened grids. '
              'Green: ahead after the correction; no shading: no difference detected. ')
    rows, facts = _wg_rows(M, [m for m in WG_MAPS if m[0] in ('bsp_r2', 'proj_bsp')], ['s0-9', 's10-19'], stage)
    FACTS.append('Widened grids, main table: ' + '; '.join(facts) + f"; outcome: {J['outcome']}")
    write('widegrid', [],
          'Engineered labels (not a clinical task): lead of the tuned quantum kernel SVM with the original and widened SVM grids. '
          'Wider grids leave the lead of the two-repetition map unchanged and remove that of the projected kernel over the tuned RBF SVM.',
          'widegrid', 'lll' + 'rrr' * 2 + 'r', tabular(head, rows),
          legend=common + f"Before the two follow-up comparator controls, which then narrow the lead of the two-repetition map over the best classical model to {d3(LC['medsiglip-448-v2'])} and {d3(LC['rad-dino'])} over the 20 seeds (Table~\\ref{{tab:lead_stages}}). Stopping criterion set in the protocol (at most 10\\% of tuned RBF picks at a grid edge in every map): not met at the widest grid. Share of tuned RBF picks at an edge: two-repetition map {edge('bsp_r2')}; projected kernel {edge('proj_bsp')}. "
                 f"The scored RBF fit stopped at the iteration cap in {pct(E[(stage, 'bsp_r2', 'rbf')]['share_pick_fit_capped'])} of the units of the two-repetition map; no quantum fit was capped.",
          font='\\footnotesize', tcs=3)
    rows, facts = _wg_rows(M, WG_MAPS, ['s0-9', 's10-19', 's0-19'], stage)
    FACTS.append('Widened grids, all five maps: ' + '; '.join(facts))
    write('widegrid_all', [],
          'Labels engineered from the kernel geometry, all five feature maps of the widened-grid rerun, on the two seed sets and on the 20 seeds together: lead of the tuned quantum kernel SVM over the tuned RBF SVM, the best classical model and the tuned linear SVM.',
          'widegrid_all', 'lll' + 'rrr' * 2 + 'r', tabular(head, rows),
          legend=common + 'Share of tuned RBF picks at a grid edge with the widest grids: ' + '; '.join(f"{n if n.startswith('ZZ') else n[0].lower() + n[1:]} {pct(E[(stage, v, 'rbf')]['share_any_edge'])}" for v, n in WG_MAPS) + '.',
          font='\\scriptsize', tcs=3)


# ----------------------------------------------------------------------------- additions of 15 Nov 2026
@table('wg2_decision.json', 'wg2_stage_table.csv', 'wg2_cv_by_C.csv')
def widegrid2():
    J = json.load(open(os.path.join(DATA, 'wg2_decision.json')))
    ST = {(r['stage'], r['model']): r for r in rd('wg2_stage_table.csv') if r['variant'] == 'bsp_r2'}
    CV = {fl(r['C']): r for r in rd('wg2_cv_by_C.csv') if r['variant'] == 'bsp_r2' and r['arm'] == 'rbf' and r['model'].startswith('both')}

    def pct(x):
        return f'{100 * fl(x):.1f}\\%'
    rows = []
    for st in ('4', '5', '6'):
        a, b = ST[(st, 'medsiglip-448-v2')], ST[(st, 'rad-dino')]
        cmax = fl(a['C_max_q_and_rbf'])
        e = int(round(math.log10(cmax)))
        met = fl(J['rbf_edge_share_by_stage'][st]) <= 0.10 and fl(J['rbf_scored_fit_capped_share_by_stage'][st]) <= 0.05
        rows.append([f'$10^{{{e}}}$', pct(J['rbf_edge_share_by_stage'][st]), pct(J['rbf_upper_C_edge_share_by_stage'][st]), pct(J['rbf_scored_fit_capped_share_by_stage'][st]),
                     pct(CV[cmax]['share_cv_fits_capped']), yn(met, good='w', bad='t'),
                     cell(d3(fl(a['lead_over_rbf_tuned'])), 'sw'), cell(d3(fl(b['lead_over_rbf_tuned'])), 'sw'),
                     cell(d3(fl(a['lead_over_bestpooled'])), 'sw'), cell(d3(fl(b['lead_over_bestpooled'])), 'sw')])
    FACTS.append('Second widening, two-repetition map: ' + J['outcome'] + f"; capped RBF CV fits {J['rbf_cv_fits_capped']} of {J['rbf_cv_fits']}")
    head = [' & \\multicolumn{5}{c}{\\textbf{Tuned RBF SVM}} & \\multicolumn{2}{c}{\\textbf{Lead over tuned RBF}} & \\multicolumn{2}{c}{\\textbf{Lead over best classical}} \\\\',
            '\\cmidrule(lr){2-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}',
            hdr(['\\shortstack{\\textbf{Largest}\\\\\\textbf{$C$}}', '\\shortstack{Picks at\\\\an edge}', '\\shortstack{Upper end\\\\of $C$}', '\\shortstack{Scored fit\\\\at the cap}',
                 '\\shortstack{CV fits at\\\\the cap}', '\\shortstack{Criterion\\\\met}', 'MedSigLIP', 'RAD-DINO', 'MedSigLIP', 'RAD-DINO'])]
    write('widegrid2', [],
          'Labels engineered from the kernel geometry (not a clinical task), second widened-grid rerun for the two-repetition feature map: the tuned RBF SVM and the quantum kernel SVM with $C$ up to $10^{6}$, $10^{8}$ and $10^{10}$ and an iteration cap of 50,000,000.',
          'widegrid2', 'lrrrrcrrrr', tabular(head, rows),
          legend='200 units (two encoders, five qubit counts, seeds 0 to 19). Picks at a grid edge: share of units in which the tuned RBF SVM selects a value at an end of its $C$ or bandwidth grid. Scored fit at the cap: share of units whose selected RBF model stopped at the iteration cap. '
                 'CV fits at the cap: share of the cross-validation fits of the RBF SVM at the largest $C$ of the row that stopped at the cap. Criterion (fixed before this run): at most 10 percent of picks at an edge, as in the first rerun, and at most 5 percent of scored fits at the cap. '
                 'Leads: difference in test accuracy, quantum kernel SVM minus comparator, mean over five qubit counts and 20 seeds; the quantum kernel SVM selects no edge value and none of its fits is capped. '
                 'The random forest, gradient boosting and the multilayer perceptron kept the grids of the original run. Green: ahead in every seed of both sets of ten.',
          font='\\footnotesize', tcs=4)


@table('scr1_gate.csv', 'scr2_gate_summary.csv', 'scr3_decision.json', 'scr3_gate_cells.csv', 'scr4_gate_status.json', 'scr4_gate_summary.csv', 'scr5_gate_status.json', 'scr5_gate_summary.csv', 'scr5_gate_contrasts.csv')
def screens():
    def rng(xs, n=3):
        return f'{d3(min(xs))} to {d3(max(xs))}'

    def of(k, n):
        return cell(f'{k} of {n}', 't' if k == 0 else None)
    P1, P2 = rd('scr1_gate.csv'), rd('scr2_gate_summary.csv')
    J3 = json.load(open(os.path.join(DATA, 'scr3_decision.json')))
    C3 = rd('scr3_gate_cells.csv')
    J4 = json.load(open(os.path.join(DATA, 'scr4_gate_status.json')))
    S4 = rd('scr4_gate_summary.csv')
    J5 = json.load(open(os.path.join(DATA, 'scr5_gate_status.json')))
    S5 = rd('scr5_gate_summary.csv')
    K5 = [r for r in rd('scr5_gate_contrasts.csv') if r['contrast'] == 'descriptive_quantum_minus_lr_full_temp' and r['metric'] == 'auc']
    t = lambda x: str(x).strip() in ('True', 'true', '1', '1.0')
    rows = [
        ['Quantum reservoir, echocardiography sequences', '6', of(sum(t(r['g1_pass']) for r in P1), 6), rng([fl(r['g1_gap']) for r in P1]),
         f"{sum(t(r['g2_pass']) for r in P1)} of 6", f"{sum(t(r['g3_pass']) for r in P1)} of 6", of(sum(t(r['gate_pass']) for r in P1), 6), rng([fl(r['qrc_minus_best_linear']) for r in P1])],
        ['Permutation-covariant kernel, clip sets', '6', of(sum(t(r['g1_pass']) for r in P2), 6), rng([fl(r['g1_gap']) for r in P2]),
         f"{sum(t(r['g2_pass']) for r in P2)} of 6", f"{sum(t(r['g3_pass']) for r in P2)} of 6", of(sum(t(r['cell_pass']) for r in P2), 6), rng([fl(r['quantum_minus_linear']) for r in P2])],
        ['Re-uploading circuits, matched cohorts', '24', of(J3['cells_passing_check1'], 24), rng([fl(r['check1_gap']) for r in C3]),
         f"{J3['family_rows_passing_check2']} of {J3['family_rows']}", f"{J3['family_rows_passing_check3']} of {J3['family_rows']}", of(J3['cells_passing'], 24), rng([J3['q_minus_lr_full_min'], J3['q_minus_lr_full_max']])],
        ['Learned projection with a quantum kernel', '44', of(J4['check1_pass'], 44), rng([fl(r['check1_gap']) for r in S4]),
         f"{J4['check2_pass']} of 44", f"{J4['check3_pass']} of 44", of(J4['cells_passing'], 44), rng([fl(r['auc_q_conn']) - fl(r['auc_lr_full']) for r in S4])],
        ['Density-matrix classifiers', '10', f"{J5['check1_passing']} of 10", rng([fl(r['c1_auc_gap']) for r in S5 if r['kind'] == 'clf']),
         of(J5['check2_passing'], 10), f"{J5['check3_passing']} of 10", of(J5['cells_passing'], 10), rng([fl(r['diff']) for r in K5])],
    ]
    assert len(P1) == 6 and len(P2) == 6 and len(C3) == 24 and len(S4) == 44 and len(S5) == 10 and len(K5) == 6
    FACTS.append('Screens of further designs: cells passing all three checks ' + ', '.join(str(x) for x in (sum(t(r['gate_pass']) for r in P1), sum(t(r['cell_pass']) for r in P2), J3['cells_passing'], J4['cells_passing'], J5['cells_passing'])))
    head = [' & & \\multicolumn{2}{c}{\\textbf{Check 1}} & \\textbf{Check 2} & \\textbf{Check 3} & & \\\\', '\\cmidrule(lr){3-4}',
            hdr(['\\textbf{Design}', 'Cells', 'Passes', '\\shortstack{Gap to the linear\\\\reference, AUC}', 'Passes', 'Passes', '\\shortstack{All three\\\\checks}',
                 '\\shortstack{Quantum model minus the linear\\\\model on the full embedding, AUC\\\\(unequal inputs)}'])]
    write('screens', [],
          'Exploratory screens of five further designs, each behind a gate of three checks with thresholds fixed before any accuracy was computed (one split per screen, validation rows): cells that pass each check and all three, and the quantum model against the linear model on the full embedding (the two do not read the same input).',
          'screens', 'lrcrcccr', tabular(head, rows),
          legend='Check 1: the best nonlinear or structured classical model leads the linear reference on the full embedding by at least 0.03 AUC (the gap column gives the range of that difference over the cells; for the density-matrix classifiers over the six classification cells, '
                 'where the check could also be passed by calibration or selective prediction). Check 2: the quantum kernel differs in geometry from a Gaussian kernel. Check 3: removing the two-qubit gates or couplings costs at least 0.015 AUC. '
                 'Checks 2 and 3 of the matched cohorts are counted over 96 rows (four circuits in 24 cells). Last column: range over the cells, or over the circuit rows, of the validation AUC of the quantum model minus logistic regression on the full embedding '
                 '(temperature-scaled, six classification cells, for the density-matrix classifiers). The inputs of that column are unequal: the quantum model reads 8 principal components (reservoir), 12 reduced features (covariant kernel, matched cohorts, '
                 'density-matrix classifiers) or a ten-dimensional projection learned from the full embedding, and the linear model reads the full embedding; in the first two screens the temporal and set-based classical models of Check 1 read at most 64 principal components. '
                 'No shading: no cell passes. No cell passes all three checks in any screen, so no full comparison was run.',
          font='\\footnotesize', tcs=4)


@table('ncal_rule.csv', 'ncal_wide_rule.csv')
def noisecal():
    R = {(r['reading'], r['level']): r for r in rd('ncal_rule.csv')}
    W = {(r['reading'], r['level']): r for r in rd('ncal_wide_rule.csv')}
    names = {'Ha': 'Change against the noiseless value: local kernel minus fidelity kernel', 'Hb': 'Local kernel minus fidelity kernel', 'Hc': 'Local kernel minus tuned RBF SVM'}
    lev = {'noiseless': 'none (shots only)', 'snap': 'calibration table', 'snap3': 'three times the table'}
    rows = []
    for h in ('Ha', 'Hb', 'Hc'):
        if rows:
            rows.append('\\midrule')
        for i, l in enumerate(('noiseless', 'snap', 'snap3')):
            r, w = R[(h, l)], W[(h, l)]
            rows.append([names[h] if i == 0 else '', lev[l], cell(r['ahead'], 'sw' if int(r['ahead']) else None), cell(r['behind'], 'sl' if int(r['behind']) else None), r['tie_within_0.02'], r['not_resolved'],
                         ('+' if fl(r['mean_diff_over_cells']) >= 0 else '$-$') + f"{abs(fl(r['mean_diff_over_cells'])):.4f}", r['outcome'], w['outcome']])
    assert all(r['cells'] == '12' for r in R.values()) and len(R) == 9 and len(W) == 9
    FACTS.append('Noise from a calibration table: ' + '; '.join(f"{h} {R[(h, 'snap')]['outcome']} ({R[(h, 'snap')]['ahead']} ahead, {R[(h, 'snap')]['behind']} behind)" for h in ('Ha', 'Hb', 'Hc')))
    write('noisecal', [],
          'Exploratory simulation with gate and readout errors from a device calibration table at 12, 16 and 20 qubits (1,024 shots, 400 training rows, 10 seeds, 12 cells): a kernel of one-qubit expectations and connected neighbour correlators against the fidelity kernel and against the tuned RBF SVM, test AUC.',
          'noisecal', 'llrrrrrll', tabular(hdr(['\\textbf{Contrast}', '\\textbf{Device errors}', 'Ahead', 'Behind', '\\shortstack{Tie within\\\\0.02}', '\\shortstack{Not\\\\resolved}', '\\shortstack{Mean\\\\difference}',
                                             '\\shortstack{Result by\\\\the rule}', '\\shortstack{With wider\\\\quantum grids}']), rows),
          legend='Cells: two MNIST tasks and the MIMIC-CXR insurance label with two encoders, at 12, 16 and 20 qubits. Both quantum kernels are measured with 1,024 shots per circuit. A cell is ahead or behind when the mean difference over 10 seeds is at least 0.01 AUC with a Holm-adjusted $p$ below 0.05, '
                 'tied when its 90\\% interval lies within 0.02, and not resolved otherwise; an outcome is a tie when at least 8 of 12 cells tie and mixed when no outcome reaches 8. The rule was fixed before the run; the column with wider grids for the quantum arms was added after the result was known. '
                 'The sampled fidelity matrix is projected to the nearest positive semidefinite matrix on the training rows and used as measured on the test rows.',
          font='\\footnotesize', tcs=4)


# ----------------------------------------------------------------------------- interpretability rounds (supplement): S8, S9b, F1, F2
S8R = {'R1': 'Importance rankings of the quantum and RBF models agree (Spearman at least 0.8)',
       'R2': 'The fidelity kernel factorises over the qubits',
       'R3': 'The most important component reflects patient age',
       'R4': 'Attribution is concentrated (three qubits carry at least half of the Shapley share)',
       'R5': 'The rows on which the quantum and RBF models disagree differ from the rest',
       'R6': 'Entanglement entropy relates to the margin',
       'R7': 'Two-qubit correlators matter',
       'R8': 'Entanglement matters at circuit level',
       'N1': 'Permutation null: the correlation of the decision function with age exceeds the null',
       'N2': 'Permutation null: the age correlation of the most important component exceeds the null',
       'N3': 'Permutation null: the agreement of quantum and RBF importances exceeds the null',
       'N4': 'Permutation null: the largest importance exceeds the null',
       'B1': 'The age link of the most important component survives control for view and portable',
       'B2': 'The age link of the decision function survives the same control',
       'B3': 'The most important component is carried by the view (partial correlation given age)',
       'B4': 'Age has the largest partial $R^2$ of the decision score, at least 0.10'}


def _holds_table(name, caption, legend_, groups, encs):
    """groups: list of (label, {enc: (holds, cells)})."""
    rows = []
    for label_, d in groups:
        row = [label_]
        for e in encs:
            h, n = d.get(e, (None, None))
            row.append('--' if n in (None, 0) else cell(f'{h} of {n}', 'w' if h == n else ('t' if h == 0 else 'l')))
        rows.append(row)
    write(name, [], caption, name, 'l' + 'c' * len(encs), tabular(hdr(['\\textbf{Analysis}'] + [f'\\textbf{{{enc(e)}}}' for e in encs]), rows), legend=legend_, font='\\footnotesize', tcs=5)


@table('s8_readings_cells.csv')
def s8_interpretability():
    R = rd('s8_readings_cells.csv')
    encs, rids = [], []
    for r in R:
        if r['enc'] not in encs:
            encs.append(r['enc'])
        if r['reading'] not in rids:
            rids.append(r['reading'])
    groups = []
    for rid in rids:
        d = {}
        for e in encs:
            sub = [r for r in R if r['reading'] == rid and r['enc'] == e]
            d[e] = (sum(tb(r['holds']) for r in sub), len(sub))
        groups.append((S8R.get(rid, esc(rid)), d))
    FACTS.append('S8 outcomes (cells in which each holds): ' + '; '.join(f"{rid}: " + ', '.join(f'{e} {d[e][0]}/{d[e][1]}' for e in encs) for rid, (_, d) in zip(rids, groups)))
    _holds_table('s8_interpretability',
                 'What the quantum kernel SVM uses: the outcomes set in the protocol and the number of cells (number of qubits and training size) in which each holds, per encoder.',
                 'An outcome is supported for an encoder when it holds in all its cells. Green: holds in every cell; no shading: in none; red: in some.', groups, encs)


@table('s9b_partial_readings.csv', 's9b_null.csv', 's9b_rotation.csv', 's9b_disagree.csv')
def s9b_interpretability():
    srcs = [('s9b_rotation.csv', [('pca_order_effect_quantum', 'Rotation: the concentration of importance on the first components is an effect of the PCA order')]),
            ('s9b_null.csv', [(k, f'Label-permutation null, check {k}') for k in ('N1', 'N2', 'N3', 'N4')]),
            ('s9b_partial_readings.csv', [(k, f'Partial correlations and regression, check {k}') for k in ('B1', 'B2', 'B3', 'B4')]),
            ('s9b_disagree.csv', [('D1', 'Stricter test: the rows on which the quantum and RBF models disagree differ in age')])]
    encs, groups = [], []
    for f, cols in srcs:
        R = rd(f)
        for r in R:
            if r['enc'] not in encs:
                encs.append(r['enc'])
        for col, label_ in cols:
            if col not in R[0]:
                continue
            d = {e: (sum(tb(r[col]) for r in R if r['enc'] == e), sum(1 for r in R if r['enc'] == e)) for e in encs}
            groups.append((S8R.get(col, label_), d))
    FACTS.append('S9b readings: ' + '; '.join(f"{g[0][:60]}: " + ', '.join(f'{e} {g[1][e][0]}/{g[1][e][1]}' for e in encs if e in g[1]) for g in groups))
    _holds_table('s9b_interpretability',
                 'Checks of the interpretability outcomes: random rotation of the reduced features, a label-permutation null, partial correlations with age, and a stricter test of the disagreement set; number of cells in which each check holds, per encoder.',
                 'Green: holds in every cell; no shading: in none; red: in some.', groups, encs)


@table('f1_partial.csv')
def f1_age_link():
    R = rd('f1_partial.csv')
    xn = {'top_component': 'Most important component', 'decision_quantum': 'Quantum decision function'}
    sn = {'zero_age': 'none', 'p_ctrl_ap_portable': 'view and portable', 'p_ctrl_ap_portable_sex_race': 'view, portable, sex and race'}
    keys, encs = [], []
    for r in R:
        k = (r['x'], r['stat'])
        if k not in keys:
            keys.append(k)
        if r['enc'] not in encs:
            encs.append(r['enc'])
    rows, prev, facts = [], None, []
    for x, s in keys:
        if prev is not None and x != prev:
            rows.append('\\midrule')
        row = [xn.get(x, esc(x)) if x != prev else '', sn.get(s, esc(s))]
        for e in encs:
            sub = [r for r in R if r['x'] == x and r['stat'] == s and r['enc'] == e]
            if not sub:
                row += ['--'] * 3
                continue
            mp, ml = min(fl(r['abs_point']) for r in sub), min(fl(r['lo90']) for r in sub)
            nb = sum(fl(r['lo90']) >= 0.3 for r in sub)
            row += [f3(mp), f3(ml), cell(f'{nb} of {len(sub)}', 'w' if nb == len(sub) else ('t' if nb == 0 else 'l'))]
            facts.append(f'{x} {s} {e}: min {mp:.3f}, min lower bound {ml:.3f}, cells with bound >= 0.3 {nb}/{len(sub)}')
        rows.append(row)
        prev = x
    head = [' & & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{\\textbf{{{enc(e)}}}}}' for e in encs) + ' \\\\', ''.join(f'\\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}' for i in range(len(encs))),
            '\\textbf{Quantity} & \\textbf{Controlled for} & ' + ' & '.join(['\\shortstack{Smallest\\\\$|r|$} & \\shortstack{Smallest\\\\lower bound} & \\shortstack{Cells with\\\\bound $\\geq0.3$}'] * len(encs)) + ' \\\\']
    FACTS.append('F1 age link: ' + '; '.join(facts))
    write('f1_age_link', [],
          'Is the link with age explained by sex, race or the view? Absolute correlation with patient age of the most important reduced feature and of the quantum decision function, without control and as a partial correlation, over six cells per encoder: the smallest value, the smallest lower end of the 90\\% interval, and the cells in which that lower end is at least 0.3.',
          'f1_age_link', 'll' + 'rrc' * len(encs), tabular(head, rows),
          legend='The threshold 0.3 was set in the protocol. Race as recorded at admission; test rows without a recorded race are left out of the rows that control for it. Green: every cell; red: some; no shading: none.',
          font='\\footnotesize', tcs=3)


@table('f2a_tasks.csv')
def f2_precision():
    R = rd('f2a_tasks.csv')
    encs = []
    for r in R:
        if r['enc'] not in encs:
            encs.append(r['enc'])
    rows, facts = [], []
    for e in encs + ['all']:
        sub = R if e == 'all' else [r for r in R if r['enc'] == e]
        n = len(sub)
        c = {k: sum(tb(r[k]) for r in sub) for k in ('pass_auc', 'pass_flip', 'pass_jaccard', 'pass_all')}
        if e == 'all':
            rows.append('\\midrule')
        rows.append(['\\textbf{Both}' if e == 'all' else enc(e), str(n)] + [cell(f"{c[k]} of {n}", 'w' if c[k] == n else 'l') for k in ('pass_auc', 'pass_flip', 'pass_jaccard', 'pass_all')]
                    + [sci(max(abs(fl(r['auc_diff'])) for r in sub)), f"{100 * max(fl(r['sign_flip_share']) for r in sub):.2f}", f"{min(fl(r['jaccard']) for r in sub):.2f}"])
        facts.append(f"{e}: all three {c['pass_all']}/{n}")
    FACTS.append('F2 single against double precision: ' + '; '.join(facts))
    write('f2_precision', [],
          'Single against double precision: the quantum kernel SVM of the interpretability round refit in complex double precision and compared with the original single-precision decision function: tasks that pass each of the three conditions set in the protocol, and the largest deviations.',
          'f2_precision', 'lrccccrrr',
          tabular(hdr(['\\textbf{Encoder}', 'Tasks', 'AUC', 'Sign flips', 'Disagreement set', 'All three', 'Largest $|$AUC diff.$|$', 'Largest sign-flip share, \\%', 'Smallest overlap']), rows),
          legend='Conditions: absolute AUC difference at most $5\\times10^{-4}$; at most 0.5 percent of the 6,000 test decisions change sign; Jaccard overlap of the sets on which the quantum and RBF models disagree at least 0.8. Green: every task passes.',
          font='\\footnotesize', tcs=3)


@table('f5_patient_overlap.json')
def f5_patients():
    J = json.load(open(os.path.join(DATA, 'f5_patient_overlap.json')))
    rows = [[enc(k), f"{v['pool_rows']:,}", f"{v['pool_patients']:,}", f"{v['train_rows']:,}", f"{v['train_patients']:,}", f"{v['test_rows']:,}", f"{v['test_patients']:,}",
             str(v['rows_with_repeated_patient']), cell(str(v['test_train_patient_overlap_patients']), 't' if v['test_train_patient_overlap_patients'] == 0 else 'sl')] for k, v in J.items()]
    write('f5_patients', [],
          'Patients in the 36,837-row pool: rows and patients of the pool, of the training part and of the fixed test set, rows that share a patient with another row, and test patients that also occur in the training part.',
          'f5_patients', 'lrrrrrrrr',
          tabular(hdr(['\\textbf{Encoder}', 'Pool rows', 'Pool patients', 'Training rows', 'Training patients', 'Test rows', 'Test patients', 'Rows with a repeated patient', 'Test patients in training']), rows),
          legend='One study per patient, so cross-validation folds grouped by patient are the folds already used.', font='\\footnotesize', tcs=3)


# ----------------------------------------------------------------------------- hybrid and learned kernels, follow-up rounds
HYBN = {'HB_mkl': 'hybrid set, learned weights', 'C7t_mkl': 'matched classical set, learned weights', 'H7_mkl': 'hybrid set without pre-tuned members, learned weights',
        'C7_mkl': 'classical set without pre-tuned members, learned weights', 'rbf_cv': 'tuned RBF kernel', 'fid_cv': 'tuned fidelity kernel', 'pqk_cv': 'tuned projected kernel',
        'HB_alignf': 'hybrid set, alignment weights', 'C7t_alignf': 'matched classical set, alignment weights',
        'HB_alignf(NNLS, parts_b)': 'hybrid set, alignment weights (saved first-round values)',
        'fid_ard': 'fidelity kernel, per-feature bandwidth', 'pqk_ard': 'projected kernel, per-feature bandwidth', 'rbf_ard': 'RBF kernel, per-feature bandwidth',
        'fid_ard(F1)': 'fidelity kernel, per-feature bandwidth', 'pqk_ard(F1)': 'projected kernel, per-feature bandwidth', 'rbf_ard(F1)': 'RBF kernel, per-feature bandwidth',
        'fid_ard(KTA)': 'fidelity kernel, per-feature bandwidth by alignment', 'pqk_ard(KTA)': 'projected kernel, per-feature bandwidth by alignment',
        'rbf_ard(KTA)': 'RBF kernel, per-feature bandwidth by alignment'}


def hyb_name(c):
    parts = c.split(' minus ')
    if len(parts) == 2:
        return f'{HYBN.get(parts[0], esc(parts[0]))} minus {HYBN.get(parts[1], esc(parts[1]))}'
    return esc(c)


@table('l55_cells.csv', 'l56c_cells.csv', 'l57_cells.csv', 'l57b_cells.csv')
def hybrid_followups():
    cmap = {'ahead': 'ahead', 'tied': 'tied', 'behind': 'behind', 'above 0': 'ahead', 'contains 0': 'tied', 'below 0': 'behind'}
    C = rd('l56c_cells.csv')
    B = rd('l56b_cells.csv') if os.path.exists(os.path.join(DATA, 'l56b_cells.csv')) else []
    perm = [r for r in B if r['arm'].strip() not in ('fair',)]
    studies = [('Learned multiple-kernel weights', rd('l55_cells.csv')),
               ('Supervised projection, refitted in every fold', [r for r in C if r['arm'] == 'pls']),
               ('Supervised projection fitted on permuted labels', perm),
               ('Random orthogonal projection', [r for r in C if r['arm'] == 'rand']),
               ('PCA refitted in every fold', [r for r in C if r['arm'] == 'pca']),
               ('Per-feature bandwidth, kernel-target alignment', rd('l57_cells.csv')),
               ('Per-feature bandwidth, cross-validated F$_1$', rd('l57b_cells.csv'))]
    rows, facts, first = [], [], True
    for name, R in studies:
        if not R:
            continue
        if not first:
            rows.append('\\midrule')
        first = False
        vcol = 'mean' if 'mean' in R[0] else 'estimate'
        cons = []
        for r in R:
            if r['contrast'] not in cons:
                cons.append(r['contrast'])
        tot = collections.Counter()
        for i, c in enumerate(cons):
            sub = [r for r in R if r['contrast'] == c]
            k = collections.Counter(cmap.get(r['cls'], r['cls']) for r in sub)
            tot.update(k)
            v = [fl(r[vcol]) for r in sub]
            rows.append([name if i == 0 else '', hyb_name(c), str(len(sub)), cell(str(k['ahead']), 'w' if k['ahead'] else 't'), str(k['tied']),
                         cell(str(k['behind']), 'l' if k['behind'] else 't'), dn(min(v)), dn(max(v))])
        facts.append(f"{name}: ahead {tot['ahead']}, no difference detected {tot['tied']}, behind {tot['behind']}")
    FACTS.append('Hybrid follow-ups (cells over all contrasts): ' + '; '.join(facts))
    write('hybrid_followups', [],
          'Learned and hybrid kernels, follow-up rounds: for every contrast, the number of cells (encoder and qubit range) in which the first model is ahead of, no difference from, or behind the second, and the range of the mean difference in test AUC over twenty seeds.',
          'hybrid_followups', '>{\\raggedright\\arraybackslash}p{0.17\\linewidth}>{\\raggedright\\arraybackslash}p{0.38\\linewidth}rcccrr',
          tabular(hdr(['\\textbf{Round}', '\\textbf{Contrast}', 'Cells', 'Ahead', 'Not sep.', 'Behind', 'Min.\\ diff.', 'Max.\\ diff.']), rows),
          legend='The hybrid set holds quantum and classical kernels and the matched classical set has the same size; the sets without pre-tuned members leave out the kernels whose bandwidth was tuned beforehand. '
                 'In the first round and the per-feature rounds, ahead needs a mean of at least $+0.002$, an interval above zero and a Holm-adjusted $p<0.05$ over the cells of the contrast. In the four projection rounds, ahead and behind mean that the patient-clustered 90\\% interval lies above or below zero, with no further correction; the first supervised-projection run, tuned on rows the projection had seen, is superseded and not shown. '
                 'Not separated is not an equivalence claim. Contrasts between two classical models are controls, not quantum leads.',
          font='\\scriptsize', tcs=3)


# ----------------------------------------------------------------------------- exactness of the simulators
@table('s9_exact.csv')
def exactness():
    rows, facts = [], []
    X = rd('xcheck_crosscheck.csv')
    if X:
        qs = sorted({int(r['q']) for r in X})
        for i, q in enumerate(qs):
            sub = [r for r in X if int(r['q']) == q]
            mx = max(max(fl(r['train_maxabs']), fl(r['test_maxabs'])) for r in sub)
            ident = min(fl(r['pred_identical_frac']) for r in sub)
            rows.append(['GPU tensor network against CPU matrix product state' if i == 0 else '', str(q), f'{len(sub)} kernels', sci(mx), 'predictions identical in every test row' if ident == 1 else f'predictions identical in at least {100 * ident:.1f}\\% of the test rows'])
            facts.append(f'crosscheck q{q}: max abs {mx:.2e}, min identical predictions {ident:.3f}')
        rows.append('\\midrule')
    E = rd('s9_exact.csv')
    mn = {'statevector': 'Closed-form kernel against the state vector', 'mps': 'Closed-form kernel against the matrix product state'}
    seen = []
    for r in E:
        k = (r['method'], int(r['q']))
        if k not in seen:
            seen.append(k)
    prev = None
    for m, q in seen:
        sub = [r for r in E if r['method'] == m and int(r['q']) == q]
        mx = max(fl(r['max_abs_diff']) for r in sub)
        rows.append([mn.get(m, esc(m)) if m != prev else '', str(q), f"{len(sub)} settings, {sub[0]['pairs']} pairs each", sci(mx), ''])
        facts.append(f'{m} q{q}: max abs {mx:.2e}')
        prev = m
    Hp = rd('s9_highprec.csv')
    if Hp:
        rows.append('\\midrule')
        for i, r in enumerate(Hp):
            rows.append(['Closed-form kernel against 128-bit and arbitrary-precision arithmetic' if i == 0 else '', r['d'], f"{int(r['pairs']):,} pairs ({r['mp_pairs']} at arbitrary precision), kernel values {sci(fl(r['K_min']))} to {sci(fl(r['K_max']))}",
                         sci(fl(r['max_abs_triton_vs_float128'])), 'relative ' + sci(fl(r['max_rel_triton_vs_float128'])) + '; arbitrary precision, relative ' + sci(fl(r['max_rel_triton_vs_mpmath']))])
        facts.append('high precision: max relative ' + f"{max(fl(r['max_rel_triton_vs_float128']) for r in Hp):.2e}")
    FACTS.append('Simulator exactness: ' + '; '.join(facts))
    write('exactness', [],
          'Exactness of the simulated kernels: largest absolute difference between kernel entries computed by independent methods, by number of qubits (or input dimension in the last block).',
          'exactness', 'lrlrl',
          tabular(hdr(['\\textbf{Comparison}', '$q$', '\\textbf{Cases}', 'Largest abs. diff.', '\\textbf{Note}']), rows),
          legend='The circuit has bond dimension 2, so the matrix-product-state contraction and the closed form are exact up to rounding.',
          font='\\footnotesize', tcs=3)


# ----------------------------------------------------------------------------- results of 14 Nov 2026: second selection encoder, solver check, noise model with ten seeds
@table('s6b_verdict.csv', 's6b_gaps.csv', 's6b_sel_summary.csv')
def s6b_coreset():
    V, G, S = rd('s6b_verdict.csv'), rd('s6b_gaps.csv'), rd('s6b_sel_summary.csv')
    mn = {'gm_msel': 'GradMatch', 'un_msel': 'Uncertainty'}
    ov = {(r['method'], int(float(r['N_planned']))): r for r in S}
    rows, prev = [], None
    for r in V:
        if prev is not None and r['method'] != prev:
            rows.append('\\midrule')
        N = int(float(r['N']))
        g = [x for x in G if x['method'] == r['method'] and int(float(x['N'])) == N]
        neg, pos = sum(1 for x in g if fl(x['ci90_high']) < 0), sum(1 for x in g if fl(x['ci90_low']) > 0)
        hi, lo = int(r['cells_matter_higher']), int(r['cells_matter_lower'])
        s = ov[(mn[r['method']], N)]
        rows.append([mn[r['method']] if r['method'] != prev else '', f'{N:,}', r['cells'], cell(str(hi), 'sw' if hi else 't'), cell(str(lo), 'sl' if lo else 't'),
                     dn(fl(r['mean_diff'])), dn(fl(r['min_diff'])), dn(fl(r['max_diff'])), f'{neg} / {pos}',
                     f"{fl(s['overlap_share_with_raddino_selection']):.2f}", f"{fl(s['chance_overlap']):.2f}"])
        prev = r['method']
    nz = sum(1 for x in G if fl(x['ci90_high']) < 0 or fl(x['ci90_low']) > 0)
    FACTS.append('Coreset selection on a second encoder: cells where the choice of rows matters ' + str(sum(int(r['cells_matter_higher']) + int(r['cells_matter_lower']) for r in V))
                 + f" of {sum(int(r['cells']) for r in V)}; intervals excluding zero {nz}")
    write('s6b_coreset', [],
          'Does the choice of training rows matter? The rerun of the selection code repeated with the selection made on MedSigLIP v2 embeddings (five selection seeds per method and size; GradMatch with the faster solver at every size): change of the quantum-minus-tuned-RBF difference in test AUC (coreset minus random), over six cells (two encoders, 8, 12 and 16 qubits), the cells whose 90\\% interval excludes zero, and the share of rows in common with the RAD-DINO selection of the same method, size and seed.',
          's6b_coreset', 'lrrccrrrccc',
          tabular(hdr(['\\textbf{Selection}', '\\shortstack{\\textbf{Training}\\\\\\textbf{rows}}', 'Cells', '\\shortstack{Cells\\\\higher}', '\\shortstack{Cells\\\\lower}', '\\shortstack{Mean\\\\change}', 'Smallest', 'Largest',
                       '\\shortstack{Excludes zero:\\\\lower / higher}', '\\shortstack{Shared with\\\\first selection}', '\\shortstack{By\\\\chance}']), rows),
          legend='Cells higher and lower: the change exceeds 0.005 AUC in absolute value and its 90\\% interval excludes zero (set in the protocol); no shading: none. Excludes zero: cells with a negative / positive change whose 90\\% interval excludes zero; all of these changes are below the margin. Shared with first selection: share of rows in common with the RAD-DINO selection, mean over the five selection seeds, beside the share expected by chance for two random draws of that size. The random reference scores are the original ones of the earlier runs. At 8,000 and 16,000 rows the models of the coreset arms were tuned on selected rows without a pathology finding (see the text).',
          font='\\footnotesize', tcs=4)


@table('f3_results.csv')
def f3_solver():
    A = rd('f3_results.csv')
    R = [r for r in A if r['status'] == 'finished']
    if not R:
        raise ValueError('no finished draw in f3_results.csv')
    rows = []
    for r in R:
        ok = tb(r['passes_098'])
        rows.append([r['draw'], f"{int(float(r['n_exact'])):,}", f"{fl(r['overlap_share_exact_vs_production']):.4f}", f"{int(float(r['rows_differing_from_production'])):,}",
                     yn(ok, good='t', bad='l'), f"{fl(r['overlap_share_exact_vs_fast_same_gradients']):.4f}", f"{int(float(r['rows_differing_exact_vs_fast'])):,}",
                     f"{fl(r['overlap_share_fast_cpu_vs_production']):.4f}"])
    left = len(A) - len(R)
    FACTS.append(f'Solver check at 16,000 rows: {len(R)} of {len(A)} selection seeds finished; shares with the original selection ' + ', '.join(f"{fl(r['overlap_share_exact_vs_production']):.4f}" for r in R))
    write('f3_solver', [],
          'Check of the faster solver against the original solver of the selection code, GradMatch selection at 16,000 rows: rows selected by the original solver in a rerun on CPU that are also in the original selection (made on GPU with the faster solver), and the control with both solvers on identical gradients.',
          'f3_solver', 'crrrcrrr',
          tabular(hdr(['\\textbf{Selection seed}', 'Rows', '\\shortstack{Share with the\\\\saved selection}', '\\shortstack{Stored rows\\\\not selected}', '\\shortstack{At least\\\\0.98}',
                       '\\shortstack{Original against faster solver,\\\\identical gradients: share}', '\\shortstack{Rows that\\\\differ}', '\\shortstack{Faster solver on CPU\\\\against saved selection}']), rows),
          legend='Threshold set in the protocol: a share of at least 0.98 with the original selection in every selection seed checked; below it the arm is labelled a non-exact-solver result. '
                 + (f'The check of {left} further selection seed is not reported.' if left == 1 else (f'The checks of {left} further selection seeds are not reported.' if left else 'Both selection seeds of the check are finished.')),
          font='\\footnotesize', tcs=5)


@table('prop_summary.csv')
def smallangle():
    S = [r for r in rd('prop_summary.csv') if r['beta_name'] == '1/sqrt(q/16)']
    REAL = ['medsiglip-448', 'rad-dino', 'vit-patch32-cls']
    g2 = lambda x: ('%.2g' % x)
    rows = []
    for lab in ['16', '32', '64', '128', '256', '512', 'full']:
        if lab == 'full':
            rr = [max((r for r in S if r['data'] == d), key=lambda r: int(r['q'])) for d in REAL]
            uu = [r for r in S if r['data'] == 'uniform' and r['q'] == '1152']
            qn, bn = 'full', ' or '.join(sorted({'%.3f' % fl(r['beta']) for r in rr}))
        else:
            rr = [r for r in S if r['data'] in REAL and r['q'] == lab]
            uu = [r for r in S if r['data'] == 'uniform' and r['q'] == lab]
            qn, bn = lab, '%.3f' % fl(uu[0]['beta'])
        if len(rr) != 3 or len(uu) != 1:
            raise ValueError('prop_summary.csv: unexpected rows at q = %s' % lab)
        ga = [fl(r['gamma_gaussian_over_gamma_scale_mean']) for r in rr]
        rows.append([qn, bn, g2(fl(uu[0]['mean_rel_R'])), g2(fl(uu[0]['max_rel_R'])), g2(max(fl(r['mean_rel_R']) for r in rr)), g2(max(fl(r['max_rel_R']) for r in rr)),
                     g2(max(fl(r['mean_abs_dK_weighted']) for r in rr)), g2(max(fl(r['max_abs_dK_weighted']) for r in rr)), '%.2f to %.2f' % (min(ga), max(ga))])
    FACTS.append('Small-angle form under the bandwidth rule: relative error of the exponent on the features of the paper ' + ', '.join(f'q {r[0]}: mean {r[4]}, largest {r[5]}' for r in rows))
    head = [' & & \\multicolumn{2}{c}{\\textbf{Uniform inputs}} & \\multicolumn{4}{c}{\\textbf{Training rows of the three encoders}} & \\\\', '\\cmidrule(lr){3-4}\\cmidrule(lr){5-8}',
            hdr(['$q$', '$\\beta$', '\\shortstack{Relative error\\\\of the exponent:\\\\mean}', 'Largest', '\\shortstack{Relative error\\\\of the exponent:\\\\mean}', 'Largest',
                 '\\shortstack{Difference of\\\\kernel entries:\\\\mean}', 'Largest', '\\shortstack{Gaussian coefficient\\\\over default RBF\\\\coefficient}'])]
    write('smallangle', [],
          'The small-angle form of Proposition~\\ref{prop:gaussian} under the bandwidth rule $\\beta=1/\\sqrt{q/16}$: relative error of the exponent (the remainder of Eq.~\\ref{eq:smallangle} divided by $Q$) over pairs of rows, and absolute difference between the kernel entry and the Gaussian $e^{-Q}$.',
          'smallangle', 'ccccccccc', tabular(head, rows),
          legend='Uniform inputs: 160 rows uniform in $[-1,1]^q$ per seed (12,720 pairs), five seeds. Training rows: 400 training rows per seed of the original subsets (79,800 pairs), five seeds, preprocessing fitted on the training rows; the largest value over the three encoders is shown. '
                 'Full: every embedding dimension (1,152 for MedSigLIP, 768 for RAD-DINO and ViT-B/32; uniform inputs at 1,152). Last column: $\\frac34\\beta^2$ divided by the default coefficient $1/(q\\,\\mathrm{Var})$ of the RBF kernel, smallest and largest over the encoders. '
                 'The check was specified after the main results. The proposition applies to the rows with $\\beta\\le\\frac14$ (256 qubits and more).',
          font='\\footnotesize', tcs=4)


NZ_LEVEL = {'half': '$\\frac12\\times$', 'base': '$1\\times$', 'double': '$2\\times$'}


@table('nz_contrasts.csv', 'nz_reading_n3.csv', 'nz_cell_summary.csv', 'nz_facts.csv')
def noise_v3():
    C, K3, CS = rd('nz_contrasts.csv'), rd('nz_reading_n3.csv'), rd('nz_cell_summary.csv')
    FA = {r['key']: r['value'] for r in rd('nz_facts.csv')}

    def con(metric, m, q, contrast, level, mode, proj):
        x = [r for r in C if r['metric'] == metric and r['model'] == m and r['q'] == str(q) and r['contrast'] == contrast and r['level'] == level and r['mode'] == mode and r['proj'] == proj]
        assert len(x) == 1, (metric, m, q, contrast, level, mode, proj, len(x))
        return x[0]

    def chg(r):
        return cell(dn(fl(r['delta_mean']), 3), 't' if r['reading'] == 'unchanged within 0.02' else None)
    slope = {(r['model'], r['q'], r['level']): fl(r['affine_slope']) for r in K3}
    encs = ['rad-dino', 'medsiglip-448']
    rows, n_unch, n_all = [], 0, 0
    for m in encs:
        for q in (4, 6, 8):
            if rows:
                rows.append('\\midrule')
            for i, lv in enumerate(('half', 'base', 'double')):
                e, s, a, b = (con('test_f1', m, q, 'q_minus_noiseless', lv, 'exp', 'psd'), con('test_f1', m, q, 'q_minus_noiseless', lv, 'shots', 'psd'),
                              con('test_auc', m, q, 'q_minus_noiseless', lv, 'shots', 'psd'), con('test_f1', m, q, 'q_minus_rbfcv', lv, 'shots', 'psd'))
                n_all += 3
                n_unch += sum(x['reading'] == 'unchanged within 0.02' for x in (e, s, a))
                rows.append([enc(m) if i == 0 else '', str(q) if i == 0 else '', NZ_LEVEL[lv], chg(e), cin(fl(e['t90_low']), fl(e['t90_high']), 3), chg(s), cin(fl(s['t90_low']), fl(s['t90_high']), 3),
                             chg(a), dn(fl(b['delta_mean']), 3), cin(fl(b['t90_low']), fl(b['t90_high']), 3), f"{slope[(m, str(q), lv)]:.2f}"])
    FACTS.append(f'Noise model, ten seeds: {n_unch} of {n_all} printed changes against the noiseless kernel read unchanged within 0.02')
    write('noise_v3', [],
          'Noise model with ten seeds: change of the quantum kernel SVM against its own noiseless kernel under uniform depolarising gate noise and symmetric readout error, at half, once and twice the base rates (0.001 per one-qubit gate, 0.01 per two-qubit gate, readout 0.02), with the exact noisy expectation and with 4,096 shots per entry; the difference to the tuned RBF SVM; and the slope of the noisy against the noiseless kernel entries. 400 training rows, mean over 10 seeds.',
          'noise_v3', 'lcccccccccc',
          tabular(['\\multirow{2}{*}{\\textbf{Encoder}} & \\multirow{2}{*}{$q$} & \\multirow{2}{*}{\\shortstack{Noise\\\\level}} & \\multicolumn{2}{c}{\\shortstack{Change of F$_1$,\\\\exact expectation}} & \\multicolumn{2}{c}{\\shortstack{Change of F$_1$,\\\\4,096 shots}} & \\shortstack{Change of AUC,\\\\4,096 shots} & \\multicolumn{2}{c}{\\shortstack{Quantum minus tuned RBF,\\\\F$_1$, 4,096 shots}} & \\multirow{2}{*}{\\shortstack{Kernel\\\\slope}} \\\\',
                   '\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){9-10}',
                   ' &  &  & Mean & 90\\% interval & Mean & 90\\% interval & Mean & Mean & 90\\% interval &  \\\\'], rows),
          legend='Changes are against the exact noiseless kernel of the same seed; intervals are Student $t$ intervals over the 10 seeds. The 4,096-shot arm is the mean over 20 independent shot draws per seed, with the sampled training kernel projected to the nearest positive semidefinite matrix. No shading: unchanged within 0.02 by the pre-specified rule (the interval lies inside $\\pm0.02$). No difference to the tuned RBF SVM is detected after the Holm correction over the six cells; that column is not an equivalence test. Kernel slope: least-squares slope of the noisy on the noiseless off-diagonal training entries (exact expectation).',
          font='\\footnotesize', tcs=3)
    cm = {(r['model'], r['q'], r['key']): r for r in CS}
    arms = [('rbf_cv', '\\shortstack{Tuned\\\\RBF}'), ('rbf_bal', '\\shortstack{RBF,\\\\$C=1$}'), ('linear_bal', '\\shortstack{Linear,\\\\$C=1$}'), ('q|noiseless|exp|raw', '\\shortstack{Quantum,\\\\noiseless}'),
            ('q|base|exp|psd', '\\shortstack{Quantum, noise,\\\\exact expectation}'), ('q|base|shots|psd', '\\shortstack{Quantum, noise,\\\\4,096 shots}')]
    na = len(arms)
    rows = []
    for col, name in (('f1_mean', 'Test F$_1$'), ('auc_mean', 'Test AUC')):
        if rows:
            rows.append('\\midrule')
        rows.append(f'\\multicolumn{{{2 + na}}}{{l}}{{\\textbf{{{name}}}}} \\\\')
        for m in encs:
            for i, q in enumerate((4, 6, 8)):
                rows.append([enc(m) if i == 0 else '', str(q)] + [f3(fl(cm[(m, str(q), k)][col])) for k, _ in arms])
    write('noise_v3_arms', [],
          'Noise model with ten seeds: mean test F$_1$ and AUC of every model at the base noise level (400 training rows, 10 seeds). The quantum kernel SVM uses $C=1$; the tuned RBF SVM is tuned by cross-validation on the same 400 rows.',
          'noise_v3_arms', 'lc' + 'c' * na,
          tabular(hdr(['\\textbf{Encoder}', '$q$'] + [n for _, n in arms]), rows),
          legend=f"Labelling every test row positive gives F$_1$ {fl(FA['f1_all_positive_mean']):.3f} (share of the positive class {fl(FA['test_prevalence_mean']):.3f}). The tuned RBF SVM selects the largest $C$ of its grid in {FA['rbf_C_at_upper_edge']} of {FA['n_tasks']} fits and the smallest numeric kernel coefficient in {FA['rbf_gamma_at_lower_edge']}.",
          font='\\footnotesize', tcs=5)


# ----------------------------------------------------------------------------- additions of 16 Nov 2026
# Follow-up comparator controls of the engineered-label lead of the two-repetition feature map (kernel ridge in closed form,
# retuned perceptron and gradient boosting; the perceptron on a grid widened in stages), the lead by number of
# qubits, and the same feature map on the insurance label.
CMP_ENCS = ['medsiglip-448-v2', 'rad-dino']
CMP_QS = ['4', '6', '8', '11', '16']
CMP_STORED = ['k5_pca_logreg', 'k5_rbf', 'stored_pca_rf', 'stored_pca_hgb', 'stored_pca_mlp',
              'k5_full_logreg', 'k5_full_rbf', 'stored_full_rf', 'stored_full_hgb', 'stored_full_mlp']


def signflip_p(ds):
    """Exact two-sided sign-flip p of the mean of paired differences (all sign patterns)."""
    sums = [0.0]
    for d in ds:
        sums = [s + d for s in sums] + [s - d for s in sums]
    obs = abs(math.fsum(ds)) - 1e-12
    return sum(1 for s in sums if abs(s) >= obs) / float(len(sums))


def atb(ds, tol=1e-12):
    """Seeds ahead, tied and behind."""
    return sum(1 for d in ds if d > tol), sum(1 for d in ds if abs(d) <= tol), sum(1 for d in ds if d < -tol)


def best_by_cv(pool):
    """Test accuracy of the candidate with the highest cross-validated accuracy (the first one on a tie)."""
    return pool[max(range(len(pool)), key=lambda j: (pool[j][0], -j))][1]


def cmp_units():
    """Per unit (encoder, qubits, seed): test accuracy of the quantum SVM, and cross-validated and test accuracy of
    the fifteen classical candidates, with the perceptron of the first control and with the one of the last stage."""
    P1 = {(r['model'], r['q'], r['seed']): r for r in rd('cmp_per_seed.csv')}
    P2 = {(r['model'], r['q'], r['seed']): r for r in rd('mlp_per_seed.csv')}
    U = {}
    for k, a in P1.items():
        b = P2[k]
        pair = lambda r, c: (fl(r[c + '_cv_acc']), fl(r[c + '_acc']))
        base = [pair(a, c) for c in CMP_STORED]
        new = lambda mp, mf: [pair(a, 'krr_rbf'), mp, pair(a, 'pca_hgb_rt'), mf, pair(a, 'full_hgb_rt')]
        U[k] = {'q_svm': fl(b['q_svm_acc']), 'cmp': base + new(pair(a, 'pca_mlp_rt'), pair(a, 'full_mlp_rt')),
                's3': base + new(pair(b, 's4_pca'), pair(b, 's4_full'))}
    return U


@table('cmp_arm_means.csv', 'cmp_contrasts.csv', 'cmp_decision.json')
def comparators():
    A = {(r['seedset'], r['model'], r['arm']): fl(r['test_acc_mean']) for r in rd('cmp_arm_means.csv')}
    C = {(r['quantum_arm'], r['seedset'], r['model'], r['comparator']): r for r in rd('cmp_contrasts.csv')}
    G = json.load(open(os.path.join(DATA, 'cmp_decision.json')))['grid_points']
    st = lambda r: {'ahead': 'sw', 'behind': 'sl'}.get(r['reading'], 't')
    rows, facts = [], []
    for s in ('s0-9', 's10-19', 's0-19'):
        if rows:
            rows.append('\\midrule')
        for i, m in enumerate(CMP_ENCS):
            qs, qk = C[('q_svm', s, m, 'best_enlarged')], C[('q_krr', s, m, 'best_enlarged')]
            rows.append([WG_SETS[s] if i == 0 else '', enc(m)]
                        + [f"{A[(s, m, a)]:.4f}" for a in ('q_svm', 'q_krr', 'rbf_tuned', 'krr_rbf', 'mlp_retuned', 'hgb_retuned', 'best_enlarged')]
                        + [cell(f"{dn(fl(qs['delta_mean']))} ({pf(fl(qs['p_adjusted']))})", st(qs)),
                           cell(f"{dn(fl(qk['delta_mean']))} ({pf(fl(qk['p_adjusted']))}; {pf(fl(qk['p_two_sided']))})", st(qk))])
            facts.append(f"{s} {m}: quantum SVM {fl(qs['delta_mean']):+.4f} ({qs['reading']}), quantum kernel ridge {fl(qk['delta_mean']):+.4f} ({qk['reading']})")
    FACTS.append('Comparator controls, lead over the best classical model of the enlarged set: ' + '; '.join(facts))
    head = [' & & \\multicolumn{2}{c}{\\textbf{Quantum kernel}} & \\multicolumn{5}{c}{\\textbf{Classical models}} & \\multicolumn{2}{c}{\\textbf{Lead over the best classical model}} \\\\',
            '\\cmidrule(lr){3-4}\\cmidrule(lr){5-9}\\cmidrule(lr){10-11}',
            hdr(['Seeds', '\\textbf{Encoder}', 'SVM', '\\shortstack{Kernel\\\\ridge}', '\\shortstack{RBF\\\\SVM}', '\\shortstack{RBF kernel\\\\ridge}', 'Perceptron', 'Boosting', '\\shortstack{Best\\\\classical}',
                 '\\shortstack{Quantum SVM\\\\(adjusted $p$)}', '\\shortstack{Quantum kernel ridge\\\\(adjusted $p$; unadjusted $p$)}'])]
    write('comparators', [],
          'Labels engineered from the kernel geometry (not a clinical task), comparator control of the lead of the two-repetition feature map: kernel ridge classifiers solved in closed form and a retuned multilayer perceptron and gradient boosting, beside the original quantum kernel SVM and tuned RBF SVM.',
          'comparators', 'll' + 'r' * 9, tabular(head, rows),
          legend='Test accuracy, mean over 4, 6, 8, 11 and 16 qubits and the seeds of the row (200 units in all). Kernel ridge: a classifier solved in closed form, without an iterative solver, '
                 f"on the quantum kernel ({G['krr_q']} ridge values) and on the RBF kernel ({G['krr_rbf']} grid points: the same ridge values and twelve bandwidths). "
                 f"Perceptron and boosting: retuned on {G['mlp_retuned_per_feature_set']} and {G['hgb_retuned_per_feature_set']} grid points on the reduced features and on the full embedding; the feature set with the higher cross-validated accuracy is shown. "
                 'Quantum SVM and RBF SVM: the original models of the second rerun with $C$ up to $10^{8}$. Best classical: the candidate with the highest cross-validated accuracy among the ten saved candidates and the five new ones. '
                 'Lead: quantum model minus best classical model, paired over seeds, exact sign-flip test. Adjusted $p$: twelve times $p$, the largest value that the Holm correction over the twelve feature maps of the original run can give. '
                 'Green: ahead after the adjustment; no shading: no difference detected after the adjustment, with the unadjusted $p$ printed beside the adjusted one.',
          font='\\footnotesize', tcs=3)


MLP_STAGE_NAME = {'comparators run (stored)': 'First control, stored fits', 'stage 0': 'Stage 0, same grid fitted again', 'stage 1': 'Stage 1', 'stage 2': 'Stage 2', 'stage 3': 'Stage 3', 'stage 4': 'Stage 4'}


@table('mlp_contrasts.csv', 'mlp_decision.json', 'mlp_stage_means.csv', 'mlp_edge_shares.csv', 'mlp_best_picks.csv')
def mlp_stages():
    J = json.load(open(os.path.join(DATA, 'mlp_decision.json')))
    C = {(r['stage'], r['seedset'], r['model'], r['comparator']): r for r in rd('mlp_contrasts.csv')}
    S = {(r['stage'], r['seedset'], r['model'], r['arm']): r for r in rd('mlp_stage_means.csv')}
    E = {(r['stage'], r['hyperparameter'].split(' (')[0], r['side']): fl(r['share_of_units_with_the_pick_there'])
         for r in rd('mlp_edge_shares.csv') if r['feature_set'] == 'pca' and r['scope'] == 'both encoders'}
    B = {r['stage']: r['n_units_picked'] for r in rd('mlp_best_picks.csv') if r['scope'] == 'both encoders' and r['candidate'] in ('pca:mlp_retuned', 'pca:mlp_widened')}
    R = J['the_rule_read_at_every_stage']
    stages = ['comparators run (stored)'] + ['stage %d' % k for k in J['stages_complete']]
    pts = lambda sname: int(re.search(r'\[(\d+) points', J['stage_grids']['0' if sname.startswith('comp') else sname.split()[-1]]['pca']).group(1))
    pct = lambda x: f'{100 * x:.1f}\\%'
    rows, facts = [], []
    for sname in stages:
        lead = [C[(sname, 's0-19', m, 'best_classical')] for m in CMP_ENCS]
        n_ahead = sum(C[(sname, s, m, 'best_classical')]['reading'] == 'ahead' for s in ('s0-9', 's10-19') for m in CMP_ENCS)
        ratio = [R[sname]['ratio_to_the_original_lead'][m] for m in CMP_ENCS]
        acc = [fl(S[(sname, 's0-19', m, 'mlp')]['test_acc_mean']) for m in CMP_ENCS]
        cv = [fl(S[(sname, 's0-19', m, 'mlp')]['cv_acc_mean']) for m in CMP_ENCS]
        ok = R[sname]['outcome'] == 'LEAD SURVIVES'
        rows.append([MLP_STAGE_NAME[sname], f'{pts(sname):,}']
                    + [cell(dn(fl(r['delta_mean'])), 'sw' if fl(r['delta_mean']) > 0 and fl(r['p_adjusted']) < 0.05 else 't') for r in lead]
                    + [f'{ratio[0]:.2f} / {ratio[1]:.2f}', f'{n_ahead} of 4', f'{acc[0]:.4f} / {acc[1]:.4f}', f'{cv[0]:.4f} / {cv[1]:.4f}',
                       pct(E[(sname, 'hidden layers', 'upper')]), pct(E[(sname, 'initial learning rate', 'upper')]), pct(E[(sname, 'patience of the early stopping', 'upper')]),
                       B[sname], cell('survives', 'w') if ok else cell('lost', 't')])
        facts.append(f"{sname}: {fl(lead[0]['delta_mean']):+.4f} and {fl(lead[1]['delta_mean']):+.4f}, {n_ahead} of 4 cells ahead, {R[sname]['outcome']}")
    FACTS.append('Perceptron on a grid widened in stages, lead of the quantum SVM over the best classical model (20 seeds): ' + '; '.join(facts)
                 + f"; outcome {J['outcome']}; criterion met {J['criterion_met_for_both_feature_sets']}; points in the selection at the last stage {J['fits']['pca']['points_in_the_selection_at_the_widest_stage']}")
    head = [' & & \\multicolumn{4}{c}{\\textbf{Lead of the quantum SVM over the best classical model}} & \\multicolumn{2}{c}{\\textbf{Perceptron accuracy}} & \\multicolumn{3}{c}{\\textbf{Selections at the upper end}} & & \\\\',
            '\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-11}',
            hdr(['\\textbf{Grid of the perceptron}', '\\shortstack{Grid\\\\points}', 'MedSigLIP', 'RAD-DINO', '\\shortstack{Share of the\\\\original lead}', '\\shortstack{Cells\\\\ahead}', 'Test', '\\shortstack{Cross-\\\\validation}',
                 '\\shortstack{Largest\\\\networks}', '\\shortstack{Largest\\\\learning rate}', '\\shortstack{Longest\\\\patience}', '\\shortstack{Best classical\\\\model in}', '\\shortstack{Result by\\\\the rule}'])]
    write('mlp_stages', [],
          'Labels engineered from the kernel geometry (not a clinical task), widened-perceptron control of the lead of the two-repetition feature map: the multilayer perceptron on a grid widened in four stages by a pre-specified rule, with the same rule read at every stage.',
          'mlp_stages', 'lr' + 'r' * 4 + 'cc' + 'r' * 3 + 'rc', tabular(head, rows),
          legend='200 units (two encoders, five qubit counts, seeds 0 to 19); perceptron on the reduced features, which is the selected perceptron in every unit. Grid points: size of the grid of the stage; a unit selects among all points fitted for it up to that stage '
                 f"({J['fits']['pca']['points_in_the_selection_at_the_widest_stage']:,} at stage 4). Lead: difference in test accuracy over the 20 seeds, quantum kernel SVM minus the best classical model with the perceptron of the row. "
                 f"Share of the original lead: MedSigLIP / RAD-DINO, against {dn(J['lead_original_run']['medsiglip-448-v2'])} and {dn(J['lead_original_run']['rad-dino'])} in the original run (floor set in the protocol: {J['lead_ratio_floor']}). "
                 'Cells ahead: encoder and seed-set cells in which the quantum kernel SVM is ahead after the adjustment (twelve times the exact sign-flip $p$). Perceptron accuracy: MedSigLIP / RAD-DINO, 20 seeds. '
                 'Selections at the upper end: share of the 200 units that select the largest networks, the largest learning rate and the longest patience of the grid of the row; the rule widens an end that is selected in more than 10 percent of the units. '
                 'Best classical model in: units of 200 in which the perceptron of the row has the highest cross-validated accuracy of the fifteen classical candidates. '
                 'Result by the rule: survives if all four cells are ahead and both shares of the original lead are at least the floor; the outcome of the run is the row of stage 4.',
          font='\\footnotesize', tcs=3)


@table('cmp_by_q.csv', 'cmp_per_seed.csv', 'mlp_per_seed.csv')
def lead_by_q():
    BQ = {(r['model'], r['q']): r for r in rd('cmp_by_q.csv')}
    U = cmp_units()
    rows, facts = [], []
    for m in CMP_ENCS:
        if rows:
            rows.append('\\midrule')
        for i, q in enumerate(CMP_QS):
            b = BQ[(m, q)]
            us = [U[(m, q, str(s))] for s in range(20)]
            best = [best_by_cv(u['s3']) for u in us]
            ds = [u['q_svm'] - x for u, x in zip(us, best)]
            d, p, (a, t, h) = math.fsum(ds) / 20, signflip_p(ds), atb(ds)
            dc, pc, dk, pk = fl(b['q_svm_minus_best_enlarged']), fl(b['q_svm_p_unadjusted']), fl(b['q_krr_minus_best_enlarged']), fl(b['q_krr_p_unadjusted'])
            rows.append([enc(m) if i == 0 else '', q, f"{fl(b['q_svm_test_acc']):.4f}", f"{fl(b['best_enlarged_test_acc']):.4f}", cell(dn(dc), status(dc, pc)),
                         f"{b['q_svm_seeds_ahead']} / {b['q_svm_seeds_tied']} / {b['q_svm_seeds_behind']}", pf(pc),
                         f'{math.fsum(best) / 20:.4f}', cell(dn(d), status(d, p)), f'{a} / {t} / {h}', pf(p), cell(dn(dk), status(dk, pk))])
            facts.append(f'{m} q={q}: first control {dc:+.4f}, last stage {d:+.4f} ({a}/{t}/{h}, p {p:.4f})')
    orc = {}
    for key in ('cmp', 's3'):
        for m in CMP_ENCS:
            ds = [math.fsum(U[(m, q, str(s))]['q_svm'] - max(x[1] for x in U[(m, q, str(s))][key]) for q in CMP_QS) / 5 for s in range(20)]
            orc[(key, m)] = (math.fsum(ds) / 20,) + atb(ds)
    FACTS.append('Lead by number of qubits (20 seeds): ' + '; '.join(facts))
    FACTS.append('Lead over the classical candidate with the highest test accuracy in each unit (20 seeds; ahead/tied/behind): '
                 + '; '.join(f'{k} {m}: {v[0]:+.4f} ({v[1]}/{v[2]}/{v[3]})' for (k, m), v in sorted(orc.items())))
    head = [' & & & \\multicolumn{4}{c}{\\textbf{First control}} & \\multicolumn{4}{c}{\\textbf{Perceptron of the last stage}} & \\textbf{Quantum kernel ridge} \\\\',
            '\\cmidrule(lr){4-7}\\cmidrule(lr){8-11}\\cmidrule(lr){12-12}',
            hdr(['\\textbf{Encoder}', '$q$', '\\shortstack{Quantum\\\\SVM}', '\\shortstack{Best\\\\classical}', 'Lead', '\\shortstack{Seeds ahead /\\\\tied / behind}', '$p$',
                 '\\shortstack{Best\\\\classical}', 'Lead', '\\shortstack{Seeds ahead /\\\\tied / behind}', '$p$', '\\shortstack{Lead, first\\\\control}'])]
    write('lead_by_q', [],
          'Labels engineered from the kernel geometry (not a clinical task): the lead of the two-repetition feature map over the best classical model by number of qubits, after each of the two comparator controls, and the kernel ridge classifier on the same quantum kernel.',
          'lead_by_q', 'lc' + 'r' * 10, tabular(head, rows),
          legend='Test accuracy and differences in test accuracy over the 20 seeds, one unit per seed. First control: best classical model of the enlarged set with the perceptron retuned once. '
                 'Perceptron of the last stage: the same set with the perceptron of the fourth stage of the widening. Lead: quantum kernel SVM minus best classical model; last column: kernel ridge classifier on the quantum kernel minus the best classical model of the first control. '
                 '$p$: exact two-sided sign-flip test over the seeds, not adjusted; these contrasts are descriptive. Dark green: ahead with $p<0.05$; light green: ahead with $p\\geq0.05$; red: behind (dark with $p<0.05$).',
          font='\\footnotesize', tcs=3)


STAGE_ROWS = ['Original analysis', 'Widened SVM grids', '$C$ up to $10^{%d}$', 'First comparator control', 'Perceptron widened, last stage']


@table('fv_map_level.csv', 'wg_map_level.csv', 'wg_decision.json', 'wg2_map_level.csv', 'wg2_decision.json', 'wg2_stage_table.csv', 'cmp_contrasts.csv', 'cmp_decision.json',
       'mlp_contrasts.csv', 'mlp_decision.json')
def lead_stages():
    """Main text: the lead of the two-repetition map over the best classical model at every stage of the analysis,
    per encoder and seed set, with the seeds ahead and what each stage added."""
    key = lambda r: (r['seedset'], r['model'])
    FV = {key(r): r for r in rd('fv_map_level.csv') if r['label'] == 'huang' and r['quantum_arm'] == 'q_tuned' and r['metric'] == 'acc' and r['comparator'] == 'bestpooled' and r['variant'] == 'bsp_r2'}
    st1 = str(json.load(open(os.path.join(DATA, 'wg_decision.json')))['stage_used'])
    WG = {key(r): r for r in rd('wg_map_level.csv') if r['stage'] == st1 and r['metric'] == 'acc' and r['comparator'] == 'bestpooled' and r['variant'] == 'bsp_r2'}
    J2 = json.load(open(os.path.join(DATA, 'wg2_decision.json')))
    st2 = str(J2['stage_used'])
    W2 = {key(r): r for r in rd('wg2_map_level.csv') if r['stage'] == st2 and r['metric'] == 'acc' and r['comparator'] == 'bestpooled' and r['variant'] == 'bsp_r2'}
    cmax = {fl(r['C_max_q_and_rbf']) for r in rd('wg2_stage_table.csv') if r['stage'] == st2 and r['variant'] == 'bsp_r2'}
    assert len(cmax) == 1
    e8 = int(round(math.log10(cmax.pop())))
    C1 = {key(r): r for r in rd('cmp_contrasts.csv') if r['quantum_arm'] == 'q_svm' and r['comparator'] == 'best_enlarged'}
    G = json.load(open(os.path.join(DATA, 'cmp_decision.json')))['grid_points']
    MJ = json.load(open(os.path.join(DATA, 'mlp_decision.json')))
    last = 'stage %d' % MJ['widest_stage']
    C2 = {key(r): r for r in rd('mlp_contrasts.csv') if r['stage'] == last and r['comparator'] == 'best_classical'}
    n0 = int(re.search(r'\[(\d+) points', MJ['stage_grids']['0']['pca']).group(1))
    n3 = int(re.search(r'\[(\d+) points', MJ['stage_grids'][str(MJ['widest_stage'])]['pca']).group(1))
    added = ['grids of the pre-specified run ($C$ from $10^{-2}$ to $10^{2}$, four RBF bandwidths); ten classical candidates',
             '$C$ from $10^{-6}$ to $10^{6}$ for the quantum, RBF and linear SVMs; twelve RBF bandwidths',
             f'$C$ up to $10^{{{e8}}}$ for the quantum and the RBF SVM; iteration cap raised tenfold',
             f"kernel ridge classifiers in closed form; perceptron and gradient boosting retuned ({G['mlp_retuned_per_feature_set']} and {G['hgb_retuned_per_feature_set']} grid points)",
             f'perceptron grid widened in four stages ({n3:,} grid points in place of {n0})']
    rows, facts, orig = [], [], None
    for i, (name, D, pcol) in enumerate(zip(STAGE_ROWS, (FV, WG, W2, C1, C2), ('p_holm', 'p_holm', 'p_holm', 'p_adjusted', 'p_adjusted'))):
        assert len(D) == 6, (name, len(D))
        row = [name % e8 if '%d' in name else name, added[i]]
        for m in CMP_ENCS:
            for s_ in ('s0-9', 's10-19', 's0-19'):
                r = D[(s_, m)]
                d, pv = fl(r['delta_mean']), fl(r[pcol])
                row.append(cell(d3(d), 'sw' if d > 0 and pv < 0.05 else 't'))
        w20 = [int(D[('s0-19', m)]['wins']) for m in CMP_ENCS]
        l20 = [fl(D[('s0-19', m)]['delta_mean']) for m in CMP_ENCS]
        orig = orig or l20
        row += [f'{w20[0]} / {w20[1]}', f'{l20[0] / orig[0]:.2f} / {l20[1] / orig[1]:.2f}']
        rows.append(row)
        if i == 2:
            rows.append('\\midrule')
        facts.append(f"{row[0]}: {l20[0]:+.4f} and {l20[1]:+.4f} over 20 seeds, seeds ahead {w20[0]} and {w20[1]}")
    FACTS.append('Lead of the two-repetition map over the best classical model by stage: ' + '; '.join(facts))
    head = [' & & \\multicolumn{3}{c}{\\textbf{MedSigLIP, seeds}} & \\multicolumn{3}{c}{\\textbf{RAD-DINO, seeds}} & & \\\\',
            '\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}',
            hdr(['\\textbf{Stage}', '\\textbf{What the stage added}', '0--9', '10--19', '0--19', '0--9', '10--19', '0--19',
                 '\\shortstack{Seeds ahead\\\\of 20}', '\\shortstack{Share of the\\\\original lead}'])]
    write('lead_stages', [],
          'Engineered labels (not a clinical task): lead of the two-repetition map over the best classical model at each stage. '
          'Wider SVM grids leave it unchanged; the two comparator controls of the last two rows narrow it.',
          'lead_stages', 'll' + 'rrr' * 2 + 'cc', tabular(head, rows),
          legend='Difference in test accuracy, tuned quantum kernel SVM minus the best classical model chosen by cross-validation among the candidates of the stage, mean over 4, 6, 8, 11 and 16 qubits '
                 'and the seeds of the column. Each stage keeps what the stages above it added. Seeds ahead: seeds of the 20 with a positive difference, MedSigLIP / RAD-DINO. '
                 'Share of the original lead: lead over the 20 seeds divided by that of the first row, MedSigLIP / RAD-DINO; the floor set in the protocol for the two controls is '
                 f"{MJ['lead_ratio_floor']}. Green: ahead after the adjustment over the twelve feature maps of the original run (adjusted $p<0.05$). "
                 'The stages below the line are follow-up comparator controls; details in Supplementary Section~\\ref{sec:widegrid}.',
          font='\\footnotesize', tcs=3)


R2_FAM = [('B6', 'Tuned, minus tuned RBF SVM'), ('Ct-pca', 'Tuned, minus best of five tuned classical models on the same reduced features'),
          ('Ct-pooled', 'Tuned, minus best of ten tuned classical models'), ('RBF', 'For comparison: tuned RBF SVM minus best of ten tuned classical models'),
          ('R-tuned', 'Tuned, minus tuned one-repetition quantum SVM'),
          ('B3', '$C=1$, minus tuned RBF SVM'), ('C1-pooled', '$C=1$, minus best of ten tuned classical models'), ('R-C1', '$C=1$, minus one-repetition quantum SVM at $C=1$')]


@table('r2b_family.csv', 'r2b_hold_family.csv', 'r2b_replication.csv')
def bands_r2():
    F = [{r['family']: r for r in rd(f) if r['metric'] == 'f1'} for f in ('r2b_family.csv', 'r2b_hold_family.csv')]
    RP = {r['family']: r for r in rd('r2b_replication.csv') if r['metric'] == 'f1'}
    rows, facts = [], []
    for fam, name in R2_FAM:
        if fam == 'B3':
            rows.append('\\midrule')
        row = [name]
        for X in F:
            if fam == 'RBF':
                row += [dn(fl(X['Ct-pooled']['mean_delta']) - fl(X['B6']['mean_delta'])), '--', '--']
            else:
                r = X[fam]
                row += [cell(dn(fl(r['mean_delta'])), VER[r['verdict']]), cin(fl(r['two_lo90']), fl(r['two_hi90'])), pf(fl(r['p_holm']))]
        row.append('--' if fam == 'RBF' else f"{RP[fam]['holm_verdict_agree']} of {RP[fam]['n_cells']}")
        rows.append(row)
        if fam != 'RBF':
            facts.append(f"{fam}: {fl(F[0][fam]['mean_delta']):+.4f} ({F[0][fam]['verdict']}), {fl(F[1][fam]['mean_delta']):+.4f} ({F[1][fam]['verdict']}), cells {RP[fam]['holm_verdict_agree']} of {RP[fam]['n_cells']}")
    FACTS.append('Two-repetition map on the insurance label, F1, seeds 0 to 9 and 10 to 19: ' + '; '.join(facts))
    head = [' & \\multicolumn{3}{c}{\\textbf{Seeds 0 to 9}} & \\multicolumn{3}{c}{\\textbf{Seeds 10 to 19}} & \\\\',
            '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}',
            hdr(['\\textbf{Two-repetition quantum SVM}', 'Difference', '90\\% interval', 'Holm $p$', 'Difference', '90\\% interval', 'Holm $p$', '\\shortstack{Cells with the same\\\\result in both sets}'])]
    write('bands_r2', [],
          'The two-repetition feature map, which leads on engineered labels, on the insurance label: difference in test F$_1$ between the two-repetition quantum kernel SVM and each comparator, tuned and at $C=1$, on the two seed sets.',
          'bands_r2', 'lrrrrrrc', tabular(head, rows),
          legend='Test F$_1$ of the positive class, first model minus second, paired by seed, mean over 15 cells (three encoders, 4, 6, 8, 11 and 16 qubits) and ten seeds; the rescaling is that of the band tables. Tuned: $C$ and bandwidth by inner five-fold cross-validation on a grid of 30 points; '
                 'the classical candidates and the tuned one-repetition model are the original ones of the tuned quantum arm. Interval: two-level patient-cluster bootstrap. Holm $p$: exact sign-flip test, corrected over the families of its band. '
                 'Red: behind (corrected $p<0.05$ and interval below zero); no shading: no difference detected. Last column: cells of 15 with the same corrected result in both seed sets; the rule of the run asked for at least 13, and in no family is a cell ahead in one set and behind in the other. '
                 'The row of the tuned RBF SVM is the difference of two family means over the same seeds and cells; no interval or test was computed for it (dashes).',
          font='\\footnotesize', tcs=4)


# ----------------------------------------------------------------------------- summary of every other dataset (main text, 24 Nov 2026)
# One row per encoder or dataset: strongest classical comparator on the same features and the quantum kernel SVM, test F1 (or the
# metric of the experiment) and test AUC side by side, the difference beside them, and the result under the rule of the experiment.
DS_MARGIN = 0.02        # tie margin of the equivalence analysis (results/2026-11_method_equivalence), as in tab_equivalence
ECHO_MARGIN = 0.005     # the echocardiography round's own AUC margin (tab_f4_echo)
DS_FIND = ['Atelectasis', 'Cardiomegaly', 'Lung Opacity', 'No Finding', 'Pleural Effusion', 'Support Devices']
DS_UCI = {'breast_cancer_wdbc': 'Breast cancer', 'ionosphere': 'Ionosphere', 'sonar': 'Sonar', 'spambase': 'Spambase', 'banknote': 'Banknote',
          'pima_diabetes': 'Pima diabetes', 'statlog_heart': 'Statlog heart', 'statlog_australian': 'Statlog Australian',
          'statlog_german': 'Statlog German', 'ilpd': 'ILPD (liver)'}
DS_ECHO = {'gender': 'sex', 'ins': 'insurance', 'vjepa2-vitl': 'V-JEPA 2', 'vjepa2.1-vitl-mimic-pt-100': 'V-JEPA 2.1'}
DS_NINE = {'medsiglip-v2': 'MedSigLIP v2', 'rad-dino': 'RAD-DINO', 'vit32-timm-cls': 'ViT-B/32 timm', 'vit32-in21k-cls': 'ViT-B/32 in21k, CLS',
           'vit32-in21k-mean': 'ViT-B/32 in21k, mean', 'dinov2-base-cls': 'DINOv2-B, CLS', 'dinov2-base-mean': 'DINOv2-B, mean', 'biomedclip': 'BiomedCLIP',
           'xraysiglip': 'XraySigLIP'}
DS_CHX = [('medsiglip', 'MedSigLIP'), ('rad-dino', 'RAD-DINO'), ('xraysiglip', 'XraySigLIP'), ('vit-b32-timm', 'ViT-B/32 (timm)')]


def ds_word(lo, hi, m):
    """Result under an interval rule: inside the margin, ahead or behind (interval excludes zero, not inside the margin), else inconclusive."""
    if -m < lo and hi < m:
        return 'within margin'
    if lo > 0:
        return 'ahead'
    if hi < 0:
        return 'behind'
    return 'inconclusive'


def ds_pword(d, p):
    """Result under a paired test with no margin: ahead or behind when p < 0.05, else inconclusive."""
    if p is not None and p < 0.05:
        return 'ahead' if d > 0 else 'behind'
    return 'inconclusive'


def _ds_lv(c, q, n=3):
    """Two levels, the higher in bold (neither when they print the same)."""
    if c is None or q is None:
        return ['--', '--']
    a, b = f'{c:.{n}f}', f'{q:.{n}f}'
    if a == b:
        return [a, b]
    return [f'\\textbf{{{a}}}', b] if c > q else [a, f'\\textbf{{{b}}}']


def _ds_rng(xs, f):
    return f'{f(min(xs))}' + (' to ' if f is d3 else '--') + f'{f(max(xs))}'     # levels with an en dash, signed differences with 'to'


@table('enc_summary.csv', 'g2_cell_means.csv', 'g2_comparison.csv', 'g2_all_results.csv', 'r6_equivalence_summary.csv', 'r4_comparison.csv',
       'f4_reading.csv', 'r2_comparison.csv', 'r2_all_results.csv', 'r6_equivalence_by_cell.csv', 'r3_comparison.csv')
def datasets():
    groups, facts = [], []
    EQS = rd('r6_equivalence_summary.csv')
    EQC = rd('r6_equivalence_by_cell.csv')

    # (1) MIMIC-CXR insurance, nine encoders at q = 8: the stronger of the class-weighted linear and RBF SVMs (C = 1) by test F1
    D = {r['set']: r for r in rd('enc_summary.csv') if r['q'] == '8'}
    rows = []
    for k, _ in NINE:
        r, nm = D[k], DS_NINE[k]
        b = 'lin' if fl(r['f1_lin_mean']) >= fl(r['f1_rbf_mean']) else 'rbf'
        d, p = fl(r[f'qsvm_vs_{b}_delta_mean']), fl(r[f'qsvm_vs_{b}_p_signflip_two_sided'])
        ca, qa = fl(r[f'auc_{b}_mean']), fl(r['auc_qsvm_mean'])
        rows.append([nm + ('$^{\\dagger}$' if b == 'lin' else '')] + _ds_lv(fl(r[f'f1_{b}_mean']), fl(r['f1_qsvm_mean'])) + [d3(d)]
                    + _ds_lv(ca, qa) + [d3(qa - ca), ds_pword(d, p)])
    groups.append(('MIMIC-CXR insurance, nine encoders', rows))

    # (2) MIMIC-CXR finding labels, three encoders and q = 4, 8, 16 pooled: tuned RBF SVM; the rule fixed in advance (a label and q
    #     with the QSVM ahead of both class-weighted SVMs after Holm in at least two of three encoders)
    CM = rd('g2_cell_means.csv')
    GC = rd('g2_comparison.csv')
    auc = collections.defaultdict(list)
    for r in rd('g2_all_results.csv'):
        if r['null'] == '0' and r['classifier'] in ('qsvm_bal', 'svm_rbf_cv'):
            auc[(r['label'], r['classifier'])].append(fl(r['test_auc']))
    rows = []
    for lb in DS_FIND:
        cm = [r for r in CM if r['label'] == lb]
        cf, qf = mean([fl(r['svm_rbf_cv']) for r in cm]), mean([fl(r['qsvm_bal']) for r in cm])
        ca, qa = mean(auc[(lb, 'svm_rbf_cv')]), mean(auc[(lb, 'qsvm_bal')])
        met = 0
        for q in sorted({r['q'] for r in cm}):
            n_enc = 0
            for m in sorted({r['model'] for r in cm}):
                ok = [r for r in GC if r['label'] == lb and r['q'] == q and r['model'] == m and r['qsvm'] == 'qsvm_bal'
                      and r['baseline'] in ('svm_linear_bal', 'svm_rbf_bal') and r['sig'] == '1' and fl(r['delta_mean']) > 0]
                n_enc += len(ok) == 2
            met += n_enc >= 2
        rows.append([esc(lb)] + _ds_lv(cf, qf) + [d3(qf - cf)] + _ds_lv(ca, qa) + [d3(qa - ca), 'ahead' if met else 'inconclusive'])
    groups.append(('MIMIC-CXR, six finding labels', rows))

    # (3) CheXpert insurance, four encoders, q = 4, 8, 11, 16 pooled: tuned RBF SVM; F1 interval and rule of the equivalence analysis
    S4 = {r['subset']: r for r in EQS if r['set'] == 'r4' and r['comparison'] == 'qsvm_bal vs svm_rbf_cv' and r['metric'] == 'test_f1'}
    A4 = collections.defaultdict(list)
    for r in rd('r4_comparison.csv'):
        if r['metric'] == 'test_auc' and r['band'] == 'B' and r['qsvm'] == 'qsvm_bal' and r['baseline'] == 'svm_rbf_cv' and r['model'] != 'ALL':
            A4[r['model']].append((fl(r['base_mean']), fl(r['qsvm_mean'])))
    rows = []
    for k, nm in DS_CHX:
        s = S4[k]
        d, lo, hi = fl(s['mean_diff']), fl(s['ci90_lo']), fl(s['ci90_hi'])
        w = ds_word(lo, hi, DS_MARGIN)
        ca, qa = mean([x[0] for x in A4[k]]), mean([x[1] for x in A4[k]])
        rows.append([nm] + _ds_lv(fl(s['mean_c']), fl(s['mean_q'])) + [_dci(d, lo, hi, 3, w)] + _ds_lv(ca, qa) + [d3(qa - ca), w])
    groups.append(('CheXpert, insurance', rows))

    # (4) MIMIC-IV-ECHO: tuned quantum and tuned RBF SVM, AUC only, the round's own margin of 0.005 AUC
    rows = []
    for r in rd('f4_reading.csv'):
        d, lo, hi = fl(r['gap']), fl(r['lo90']), fl(r['hi90'])
        w = ds_word(lo, hi, ECHO_MARGIN)
        assert (w == 'within margin') == tb(r['equivalent']), r
        rows.append([f"{DS_ECHO[r['encoder']]}, {DS_ECHO[r['label']]}", '--', '--', '--'] + _ds_lv(fl(r['auc_rbf']), fl(r['auc_quantum']))
                    + [_dci(d, lo, hi, 4, w), w])
    groups.append(('MIMIC-IV-ECHO (AUC only)', rows))

    # (5) ten public tabular sets at the primary q: tuned RBF SVM, balanced accuracy; five largest differences, the other five as a range
    prim = {r['dataset']: r['q'] for r in rd('r2_comparison.csv') if r['qkind'] == 'primary_q' and r['qsvm'] == 'qsvm_b1'}
    C2 = {r['cell']: r for r in EQC if r['set'] == 'r2' and r['comparison'] == 'qsvm_b1 vs rbf_cv' and r['metric'] == 'bal_acc'}
    A2 = collections.defaultdict(list)
    for r in rd('r2_all_results.csv'):
        A2[(r['dataset'], r['q'], r['classifier'])].append(fl(r['auc']))
    U = []
    for k in DS_UCI:
        c = C2[f'{k}|{prim[k]}']
        d, lo, hi = fl(c['mean_diff']), fl(c['ci90_lo']), fl(c['ci90_hi'])
        U.append((k, fl(c['mean_c']), fl(c['mean_q']), d, lo, hi, mean(A2[(k, prim[k], 'rbf_cv')]), mean(A2[(k, prim[k], 'qsvm_b1')]), ds_word(lo, hi, DS_MARGIN)))
    top = sorted(U, key=lambda u: -abs(u[3]))[:5]
    rest = [u for u in U if u not in top]
    rows = []
    for k, cf, qf, d, lo, hi, ca, qa, w in [u for u in U if u in top]:
        rows.append([DS_UCI[k]] + _ds_lv(cf, qf) + [_dci(d, lo, hi, 3, w)] + _ds_lv(ca, qa) + [d3(qa - ca), w])
    ws = collections.Counter(u[8] for u in rest)
    rows.append(['Other five, range', '', '', _ds_rng([u[3] for u in rest], d3), '', '', _ds_rng([u[7] - u[6] for u in rest], d3),
                 ', '.join(f'{v} {k_}' for k_, v in sorted(ws.items(), key=lambda x: -x[1]))])
    facts.append('tabular: ' + ', '.join(f'{u[0]} {u[3]:+.4f} {u[8]}' for u in U))
    groups.append(('Ten public tabular sets; balanced accuracy', rows))

    # (6) MNIST and Fashion-MNIST, ten classes, fair protocol, 2000 training images, 16 qubits: untuned QSVM against the tuned RBF SVM, accuracy
    C5 = {r['cell']: r for r in EQC if r['set'] == 'r5' and r['comparison'].startswith('qsvm_b1 vs rbf_cv') and r['metric'] == 'acc'}
    rows = []
    for task, nm in (('mnist_10c', 'MNIST'), ('fmnist_10c', 'Fashion-MNIST')):
        c = C5[f'{task}|fair|2000|16|A']
        d, lo, hi = fl(c['mean_diff']), fl(c['ci90_lo']), fl(c['ci90_hi'])
        w = ds_word(lo, hi, DS_MARGIN)
        rows.append([nm] + _ds_lv(fl(c['mean_c']), fl(c['mean_q'])) + [_dci(d, lo, hi, 3, w), '--', '--', '--', w])
    groups.append(('Accuracy, ten classes', rows))

    # (7) angle encodings, MIMIC-CXR insurance (MedSigLIP and RAD-DINO, q = 4, 8, 11 pooled): class-weighted RBF SVM on each encoding's features
    S3 = {r['subset']: r for r in EQS if r['set'] == 'r3' and r['comparison'] == 'qsvm vs svm_rbf_bal' and r['metric'] == 'test_f1'}
    s = S3['E0|mimic']
    d, lo, hi = fl(s['mean_diff']), fl(s['ci90_lo']), fl(s['ci90_hi'])
    w0 = ds_word(lo, hi, DS_MARGIN)
    rows = [['E0, the paper\'s encoding'] + _ds_lv(fl(s['mean_c']), fl(s['mean_q'])) + [_dci(d, lo, hi, 3, w0), '--', '--', '--', w0]]
    rows_e0 = [list(r_) for r_ in rows]
    F3 = collections.defaultdict(list)
    for r in rd('r3_comparison.csv'):
        if r['dataset'] == 'mimic' and r['level'] == 'family' and r['q'] == 'pooled' and r['family'] not in ('E0', 'E0t'):
            F3[r['family']].append((fl(r['f1_rbf_own']), fl(r['f1_mean']), fl(r['d_rbf_own'])))
    fam = {f: [mean([x[i] for x in v]) for i in range(3)] for f, v in F3.items()}
    vw = collections.Counter(ds_word(fl(r['ci90_lo']), fl(r['ci90_hi']), DS_MARGIN) for k_, r in S3.items()
                             if k_.endswith('|mimic') and not k_.startswith('E0'))
    rows.append([f'Other {len(fam)}, range', '', '', _ds_rng([v[2] for v in fam.values()], d3), '--', '--', '--',
                 ', '.join(f'{v} {k_}' for k_, v in sorted(vw.items(), key=lambda x: -x[1]))])
    groups.append(('Angle encodings', rows))

    # (8) DYRK1A molecules (public, hybrid-kernel study, 100 seeds): tuned fidelity kernel against the tuned RBF SVM, test AUC at q = 4, 8, 12, 64.
    #     The study stores differences only; the result per q follows its rule (Holm over the 80 cells of that study), counted over the four q.
    B = sorted((r for r in rd('b01_cells.csv') if r['model'] == 'dyrk1a' and r['planted'] == 'none' and r['a'] == 'fid_cv' and r['b'] == 'rbf_cv'),
               key=lambda r: int(r['q']))
    def _bw(r):
        d = fl(r['mean'])
        return 'ahead' if fl(r['holm_better']) < 0.05 and d > 0 else ('behind' if fl(r['holm_worse']) < 0.05 and d < 0 else 'inconclusive')
    bw = collections.Counter(_bw(r) for r in B)
    rows = [[f"Tuned fidelity kernel, $q$ = {B[0]['q']} to {B[-1]['q']}", '--', '--', '--', '--', '--', _ds_rng([fl(r['mean']) for r in B], d3),
             ', '.join(f'{v} {k_}' for k_, v in sorted(bw.items(), key=lambda x: -x[1]))]]
    facts.append('DYRK1A: ' + ', '.join(f"q{r['q']} {fl(r['mean']):+.4f} {_bw(r)}" for r in B))
    groups.append(('DYRK1A molecules (AUC only)', rows))

    # (9) the largest training size: the 11 primary contrasts of the learning curves (tuned QSVM against the tuned RBF SVM, AUC, at the
    #     qubit count chosen by cross-validation; 36,837 MIMIC-CXR rows, the full training split of each public set), margin 0.005 AUC
    LN = {'ins': 'Insurance', 'pe': 'Pleural effusion', 'sd': 'Support devices', 'mnist_parity': 'MNIST parity',
          'fmnist_parity': 'Fashion-MNIST parity', 'covtype_c2': 'Covertype', 'higgs': 'HIGGS', 'adult': 'Adult'}
    encn = lambda e: 'MedSigLIP, ' if e.startswith('medsiglip') else ('RAD-DINO, ' if e.startswith('rad-dino') else '')
    big = []
    for r in rd('s5_primary.csv'):
        d, lo, hi = fl(r['gap_auc']), fl(r['ci90_low']), fl(r['ci90_high'])
        w = ds_word(lo, hi, ECHO_MARGIN)
        assert (w == 'within margin') == tb(r['equivalent']), r
        big.append(([f"{LN[r['label']]}, {encn(r['encoder'])}$q={r['q_chosen']}$", '--', '--', '--', '--', '--', _dci(d, lo, hi, 4, w), w], d))
    bw = collections.Counter(x[0][-1] for x in big)
    groups.append(('Largest training size (AUC only)', [[f'{len(big)} contrasts', '--', '--', '--', '--', '--', _ds_rng([x[1] for x in big], d3),
                                                          ', '.join(f'{v} {k_}' for k_, v in sorted(bw.items(), key=lambda x: -x[1]))]]))
    facts.append('largest size: ' + ', '.join(f"{x[0][0]} {x[1]:+.5f} {x[0][-1]}" for x in big))

    # (10) MIMIC-CXR demographic, outcome and acquisition labels: class-weighted QSVM against the class-weighted RBF SVM at C = 1
    #      (two encoders, q = 4, 8, 16 pooled, ten seeds); result by cell, sign-flip p < 0.05 two-sided
    LBL = {'age_ge65': 'Age 65 or over', 'mortality': 'Mortality', 'race_nonwhite': 'Race (non-white)', 'sex_F': 'Sex (female)', 'view_PA': 'View (PA)'}
    LV = [r for r in rd('lv2_comparison.csv') if r['baseline'] == 'rbf_bal']
    _ps = sorted(fl(r['p_signflip_two_sided']) for r in LV)       # Holm over the 30 cells of the five labels
    _hadj = {}
    _run = 0.0
    for i_, p_ in enumerate(_ps):
        _run = max(_run, min(1.0, (len(_ps) - i_) * p_))
        _hadj.setdefault(p_, _run)
    lab_rows = []
    for k, nm in LBL.items():
        rr = [r for r in LV if r['label'] == k]
        m = lambda c: mean([fl(r[c]) for r in rr])
        wc = collections.Counter(('ahead' if fl(r['delta_f1_mean']) > 0 else 'behind') if _hadj[fl(r['p_signflip_two_sided'])] < 0.05 else 'inconclusive' for r in rr)
        lab_rows.append(([f'{nm} ({len(rr)} cells)'] + _ds_lv(m('base_f1_mean'), m('qsvm_bal_f1_mean')) + [d3(m('delta_f1_mean'))]
                         + _ds_lv(m('base_auc_mean'), m('qsvm_bal_auc_mean')) + [d3(m('qsvm_bal_auc_mean') - m('base_auc_mean')),
                         ', '.join(f'{v} {k_}' for k_, v in sorted(wc.items(), key=lambda x: (-x[1], x[0])))], m('delta_f1_mean'), wc))
    lw = sum((x[2] for x in lab_rows), collections.Counter())
    groups.append(('MIMIC-CXR, five further labels', [[f'Five labels, {sum(lw.values())} cells', '--', '--', _ds_rng([x[1] for x in lab_rows], d3), '--', '--', '--',
                                                       ', '.join(f'{v} {k_}' for k_, v in sorted(lw.items(), key=lambda x: (-x[1], x[0])))]]))
    facts.append('labels: ' + ', '.join(f"{x[0][0]} {x[1]:+.4f} {x[0][-1]}" for x in lab_rows))

    # the complete table of the supplement: one row per dataset, label, encoder, encoding family, qubit count or contrast
    full = [g for g in groups]
    full[4] = ('Ten public tabular sets; balanced accuracy', [[DS_UCI[k]] + _ds_lv(cf, qf) + [_dci(d, lo, hi, 3, w)] + _ds_lv(ca, qa) + [d3(qa - ca), w]
                                                            for k, cf, qf, d, lo, hi, ca, qa, w in U])
    erows = [rows_e0[0]]
    for k_ in sorted(k for k in S3 if k.endswith('|mimic') and not k.startswith('E0')):
        s_ = S3[k_]
        lo_, hi_ = fl(s_['ci90_lo']), fl(s_['ci90_hi'])
        w_ = ds_word(lo_, hi_, DS_MARGIN)
        erows.append([k_.split('|')[0].replace('_', ' ')] + _ds_lv(fl(s_['mean_c']), fl(s_['mean_q'])) + [_dci(fl(s_['mean_diff']), lo_, hi_, 3, w_), '--', '--', '--', w_])
    full[6] = ('Angle encodings (MIMIC-CXR insurance)', erows)
    full[7] = ('DYRK1A molecules (AUC only)', [[f"Tuned fidelity kernel, $q={r['q']}$", '--', '--', '--', '--', '--', d3(fl(r['mean'])), _bw(r)] for r in B])
    full[8] = ('Largest training size (AUC only)', [x[0] for x in big])
    full[9] = ('MIMIC-CXR, five further labels', [x[0] for x in lab_rows])
    _det = ['encoders', 'findings', 'chexpert_means', 'f4_echo', 'uci', 'mnist', 'encoding', 'non_medical', 's5_scale', 'labels_v2']
    full = [(f'{g_} (Table~\\ref{{tab:{d_}}})', r_) for (g_, r_), d_ in zip(full, _det)]
    def _body(gs):
        body = []
        for gi, (gname, rows) in enumerate(gs):
            if gi:
                body.append('\\midrule')
            split2 = (len(rows) == 2 and ' (Table~' in gname)
            for i, r in enumerate(rows):
                first = ''
                if split2:
                    g0, g1 = gname.split(' (Table~', 1)
                    first = g0 if i == 0 else '(Table~' + g1
                elif i == 0:
                    # a label that may need more lines than its group has rows is set in the first row, which then grows
                    first = (f'\\multirow{{{len(rows)}}}{{=}}{{\\raggedright {gname}}}' if len(rows) > 1 else gname)
                body.append([first] + r)
        return body
    body = _body(groups)
    words = collections.Counter(r[-1] for _, rows in groups for r in rows)
    FACTS.append('Summary of other data (tab_datasets): ' + '; '.join(f'{g}: ' + ', '.join(r[-1] for r in rows) for g, rows in groups) + '; ' + '; '.join(facts))
    head = [' & & \\multicolumn{3}{c}{\\textbf{Test F$_1$ (\\%)}} & \\multicolumn{3}{c}{\\textbf{Test AUC (\\%)}} & \\\\',
            '\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}',
            hdr(['\\textbf{Dataset}', '\\textbf{Encoder or variant}', '\\shortstack{Tuned\\\\classical}', 'QSVM', '\\shortstack{Difference (points)\\\\ {[}90\\% interval{]}}',
                 '\\shortstack{Tuned\\\\classical}', 'QSVM', '\\shortstack{Difference\\\\(points)}', '\\textbf{Result}'])]
    write('datasets', [],
          'Every other dataset, label and encoder: the strongest classical comparator and the quantum kernel SVM on the same features, '
          'by test F$_1$ and AUC, with their difference and the result under the rule of each experiment.',
          'datasets', '>{\\raggedright\\arraybackslash}p{0.14\\linewidth}lrrcrrc>{\\raggedright\\arraybackslash}p{0.135\\linewidth}', tabular(head, body),
          legend='Tuned classical: the tuned RBF SVM; on the nine encoders the stronger class-weighted SVM at $C=1$ (RBF, or linear$^{\\dagger}$), '
                 'for the encodings (MIMIC-CXR insurance) the class-weighted RBF SVM at $C=1$ (neither experiment tuned a comparator). QSVM at $C=1$, tuned on MIMIC-IV-ECHO. '
                 'Tabular rows: balanced accuracy, five largest differences shown; the other five are ' + ', '.join(DS_UCI[u[0]] for u in rest) + '. '
                 'Largest size: insurance, pleural effusion, support devices (36,837 MIMIC-CXR rows, two encoders), MNIST and Fashion-MNIST parity, Covertype, HIGGS, Adult; margin 0.005 AUC. '
                 'Five labels: age 65 or over, mortality, race, sex, view (class-weighted RBF SVM, $C=1$; Holm over 30 cells; Table~\\ref{tab:labels_v2}). Largest size: Table~\\ref{tab:s5_scale}. Dash: not reported. '
                 'Result: within margin if the 90\\% interval lies inside $\\pm$\\pts{0.02}{2} ($\\pm$\\pts{0.005}{0.5} AUC on MIMIC-IV-ECHO), '
                 'ahead or behind if it otherwise excludes zero, else inconclusive; without an interval, the test of the experiment '
                 '(encoders: sign-flip $p<0.05$; finding labels: the pre-specified rule). Range rows: smallest to largest difference over the other datasets '
                 'or encoding families; their results count datasets or the variants of the encoding families. Bold: the higher of each pair. Detail: Supplementary Tables~\\ref{tab:encoders}, \\ref{tab:findings}, '
                 '\\ref{tab:chexpert_means}, \\ref{tab:f4_echo}, \\ref{tab:uci}, \\ref{tab:mnist}, \\ref{tab:encoding} and \\ref{tab:non_medical}; every row of every group: Supplementary Table~\\ref{tab:datasets_full}. '
                 'DYRK1A: test AUC over 100 seeds, tuned RBF SVM as comparator, the result at each $q$ by Holm adjustment over the 80 cells of that study.',
          font='\\scriptsize', tcs=2, stretch=1.0)
    write('datasets_full', [],
          'Every dataset, one row each: the classical comparator and the quantum kernel SVM by test F$_1$ and AUC, their difference and the result.',
          'datasets_full', '>{\\raggedright\\arraybackslash}p{0.185\\linewidth}lrrcrrc>{\\raggedright\\arraybackslash}p{0.12\\linewidth}', tabular(head, _body(full)),
          legend='Rows grouped as in Table~\\ref{tab:datasets}, with the detail table of each group. Encoding variants: MedSigLIP and RAD-DINO, $q=4$, 8 and 11 pooled. Dash: not reported.',
          font='\\scriptsize', tcs=1.5, stretch=0.84)

    # Two compact tables of the main text (25 Nov 2026): the row groups of the summary that have every cell, each with its own
    # columns. The summary by dataset family (tab_datasets) is input by the supplementary document.
    head_f = [' & \\multicolumn{3}{c}{\\textbf{Test F$_1$ (\\%)}} & \\multicolumn{3}{c}{\\textbf{Test AUC (\\%)}} & \\\\',
              '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}',
              hdr(['\\textbf{Finding label}', '\\shortstack{Tuned\\\\RBF SVM}', 'QSVM', '\\shortstack{Difference\\\\(points)}', '\\shortstack{Tuned\\\\RBF SVM}', 'QSVM', '\\shortstack{Difference\\\\(points)}', '\\textbf{Result}'])]
    _READ.update({'g2_cell_means.csv', 'g2_comparison.csv', 'g2_all_results.csv'})
    write('findings_main', [],
          'Six chest finding labels on MIMIC-CXR: the tuned RBF SVM and the quantum kernel SVM on the same features, by test F$_1$ and AUC, '
          'with their difference and the result under the pre-specified rule.',
          'findings_main', 'lrrrrrrl', tabular(head_f, [list(r) for r in groups[1][1]]),
          legend='Mean over three encoders, three qubit counts and ten seeds. QSVM at $C=1$. Result: ahead only if the QSVM is ahead of both class-weighted SVMs '
                 'after the Holm correction in at least two of the three encoders at one qubit count; otherwise inconclusive. Bold: the higher of each pair. '
                 'By cell: Supplementary Table~\\ref{tab:findings}. Every other dataset, label and encoder: Supplementary Tables~\\ref{tab:datasets_full} and~\\ref{tab:datasets}.',
          font='\\footnotesize', tcs=5)
    head_e = [' & & \\multicolumn{3}{c}{\\textbf{Test AUC (\\%)}} & \\\\',
              '\\cmidrule(lr){3-5}',
              hdr(['\\textbf{Video encoder}', '\\textbf{Label}', 'Tuned RBF SVM', 'QSVM', 'Difference (points) {[}90\\% interval{]}', '\\textbf{Result}'])]
    e_rows = []
    for r in groups[3][1]:
        enc, lab = r[0].rsplit(', ', 1)
        e_rows.append([enc, lab.capitalize()] + list(r[4:]))
    _READ.add('f4_reading.csv')
    write('echo_main', [],
          'Echocardiography cohort (MIMIC-IV-ECHO) with two video encoders: test AUC of the tuned RBF SVM and of the tuned quantum kernel SVM, '
          'their difference with its 90\\% interval, and the result.',
          'echo_main', 'llrrcl', tabular(head_e, e_rows),
          legend='Both encoders are video models of the V-JEPA~2 family, applied here to echocardiography studies. Both kernels tuned. Result: within margin if the 90\\% interval lies inside '
                 '$\\pm$\\ptsu{0.005}{0.5}{AUC}, otherwise inconclusive; no interval excludes zero. Intervals over test rows grouped by patient. Bold: the higher of each pair. '
                 'Detail: Supplementary Table~\\ref{tab:f4_echo}.',
          font='\\footnotesize', tcs=5)



@table('g2_cell_means.csv', 'g2_comparison.csv')
def findings():
    """Detail table of the six finding labels (supplement): mean test F1 of the four class-weighted models and the cells ahead after Holm."""
    CM, GC = rd('g2_cell_means.csv'), rd('g2_comparison.csv')
    arms = [('qsvm_bal', 'QSVM'), ('svm_linear_bal', 'Linear'), ('svm_rbf_bal', 'RBF'), ('svm_rbf_cv', 'Tuned RBF')]
    rows, tot = [], collections.Counter()
    for lb in DS_FIND:
        cm = [r for r in CM if r['label'] == lb]
        lv = [mean([fl(r[a]) for r in cm]) for a, _ in arms]
        b = f3(max(lv[1:]))                       # every classical model that prints the best value is in bold
        row = [esc(lb)] + [f3(lv[0])] + [f'\\best{{{f3(v)}}}' if f3(v) == b else f3(v) for v in lv[1:]]
        for a, _ in arms[1:]:
            g = [r for r in GC if r['label'] == lb and r['qsvm'] == 'qsvm_bal' and r['baseline'] == a]
            ah = sum(1 for r in g if r['sig'] == '1' and fl(r['delta_mean']) > 0)
            tot[a] += ah
            row += [d3(lv[0] - mean([fl(r[a]) for r in cm])), f'{ah} of {len(g)}']
        rows.append(row)
    FACTS.append('Finding labels (tab_findings): cells ahead after Holm ' + ', '.join(f'{a} {tot[a]}' for a, _ in arms[1:]))
    head = [' & \\multicolumn{4}{c}{\\textbf{Test F$_1$ (\\%)}} & \\multicolumn{2}{c}{\\textbf{QSVM minus linear}} & \\multicolumn{2}{c}{\\textbf{QSVM minus RBF}} & \\multicolumn{2}{c}{\\textbf{QSVM minus tuned RBF}} \\\\',
            '\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}',
            hdr(['\\textbf{Label}', 'QSVM', 'Linear', 'RBF', 'Tuned RBF'] + ['Diff. (points)', 'Cells ahead'] * 3)]
    write('findings', [],
          'Six finding labels on the MIMIC-CXR images: mean test F$_1$ of the class-weighted QSVM, linear, RBF and tuned RBF SVMs over three encoders, three qubit counts and ten seeds, and the cells in which the QSVM is ahead after correction.',
          'findings', 'lrrrrrcrcrc', tabular(head, rows),
          legend='Encoders MedSigLIP v2, RAD-DINO and XraySigLIP; $q=4$, 8 and 16 (nine cells per label). QSVM: $\\beta=1$, $C=1$. Cells ahead: one-sided sign-flip test over ten seeds, Holm-adjusted over the six labels, $p<0.05$. Bold: the best classical model.',
          font='\\footnotesize', tcs=3)


# ----------------------------------------------------------------------------- main
def run_old(fn, *args):
    before = len(WRITTEN)
    out = fn(*args)
    STATUS.append((fn.__name__, 'BUILT' if len(WRITTEN) > before else 'SKIPPED', ' '.join(WRITTEN[before:]) or 'data not there yet'))
    _READ.clear()
    return out


if __name__ == '__main__':
    run_old(legend)
    run_old(band_a)
    brows = run_old(band_b)
    R = run_old(band_c)
    run_old(overview, brows, R)
    for fn in (uci, mnist, encoding_range, chexpert, multigpu, gputypes, nvidia_mnist, equivalence, larger_n, pooling_patch, non_medical,
               state_vector, geometry, scale, encoders, labels, methods, pitfalls, noise):
        run_old(fn)
    for fn in NEW_TABLES:
        fn()
    print('\n'.join('FACT: ' + f for f in FACTS))
    with builtins.open(os.path.join(OUT, 'build_status.csv'), 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['function', 'status', 'detail'])
        w.writerows(STATUS)
    with builtins.open(os.path.join(OUT, 'table_sources.csv'), 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['table', 'data_file', 'source', 'source_commit', 'md5'])
        for t in sorted(SOURCES):
            for d in SOURCES[t]:
                m = MANIFEST.get(d, {})
                w.writerow(['tab_' + t, d, m.get('source', ''), m.get('source_commit', ''), m.get('md5', '')])
    for st in ('BUILT', 'SKIPPED', 'FAILED'):
        rows = [x for x in STATUS if x[1] == st]
        print(f'{st}: {len(rows)}')
        for x in rows:
            print(f'  {x[0]}: {x[2]}')
    sys.exit(1 if any(x[1] == 'FAILED' for x in STATUS) else 0)
