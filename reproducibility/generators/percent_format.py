#!/usr/bin/env python3
"""Percent presentation of proportion metrics (owner decision of 24 Nov 2026).

Proportions (F1, AUC, accuracy, shares) print in percent and their differences in percentage points. The source keeps
the decimal value as the first argument of a macro and the printed value as the second (macros.tex):
    \\pct{0.523}{52.3}     prints 52.3%           a level
    \\pcn{0.523}{52.3}     prints 52.3            a number whose unit follows or is stated once (tables, lists)
    \\pts{0.071}{7.1}      prints 7.1 points      a difference, last number of a list
    \\ptsu{0.02}{2}{F1}    prints 2 F1 points     a difference followed by its metric, which it absorbs
    \\ptsw{F1}             prints F1 points       the metric after a difference that closes a formula: $+\\pcn{..}{..}$ \\ptsw{F1}
The printed value is the decimal with its point moved two places (no rounding), so it keeps its significant digits.
check_numbers.py reads every .tex file with each macro replaced by its first argument (\\ptsu by "value metric",
\\ptsw by its argument), so every check compares the same text as before; one further check verifies every printed value.

build_tables.py imports table_body() and convert_text() so that the generated tables carry the macros from generation.
Usage: percent_format.py text <file.tex> ... [--dry]   convert section or figure files in place; print a log
       percent_format.py shift 0.0035                  print the shifted value
"""
import collections
import re
import sys


def shift(a):
    """'0.523' -> '52.3'; '0.0035' -> '0.35'; '0.040' -> '4.0'; '0.02' -> '2'; '0.5' -> '50'."""
    i, f = a.split('.')
    f = f + '0' * max(0, 2 - len(f))
    ip = (i + f[:2]).lstrip('0') or '0'
    fr = f[2:]
    return ip + ('.' + fr if fr else '')


TOKEN = re.compile(r'(?<![\d.\w\\{=])(0\.\d+)(?![\d.]|\})')
SEP = re.compile(r'\$?\s*(?:,|and|to|or|,\s*and|/|;)\s*\$?\s*(?:\\pm\s*|\$-\$|\$\+\$|[+-])?\s*\Z')
METRIC = re.compile(r'(\$?)[ ~](test accuracy|balanced accuracy|accuracy|F1|F\$_1\$|AUC|AUROC)(?![\w$])')
SIGN = re.compile(r'(?:[+-]|\$-\$|\$\+\$|\\pm\s*)\s*\Z')
NOT_NEAR = re.compile(r'(\$p\s*[=<>]\s*\Z|\bp\s*[=<>]\s*\Z|\$p\$[^.;$]{0,28}\Z|p\\le\s*\Z|p\\ge\s*\Z|\\le\s*\Z|\\ge\s*\Z|\$t\$[^.;]{0,20}\Z|'
                      r'\\beta\s*=?\s*\Z|\\lambda\s*=?\s*\Z|\\gamma\s*=?\s*\Z|\$C\s*=\s*\Z|\\\{[^$]*\Z|\\beta\$?\s+(?:at|fixed at|of|is)[^.;$]{0,18}\Z|\\times\s*[\d.]+\s*=\s*\Z|R\^2\$?[^.;]{0,20}\Z|slope[^.;]{0,90}\Z|encoders\s+differ by less than\s*\Z|rates?\b[^.;]{0,25}\(\s*\Z|cosine[^.;]{0,15}\Z|correlat[^.;]{0,20}\Z|'
                      r'Spearman[^.;]{0,20}\Z|\\times\s*\Z|ratio[^.;]{0,15}\Z|relative error[^.;]{0,20}\Z|tolerance[^.;]{0,10}\Z|'
                      r'rate\s+(?:of\s+)?\$?\Z|rates?\s+\$?\Z|\bp(?:-|\s)values?\s*(?:of\s*)?\$?\Z|geometric difference[^.;]{0,20}\Z|'
                      r'Python \Z|scikit-learn \Z|NumPy \Z|SciPy \Z|pandas \Z|Qiskit \Z|cuQuantum \Z|cuTensorNet \Z|Programme \Z|'
                      r'scale=\Z|width=\Z|\bweight(?:s)?\s+\$?\Z|entr(?:y|ies)\s+(?:of\s+)?\$?\Z|median entry[^.;]{0,10}\Z|test (?:statistic|is below)[^.;]{0,6}\Z)', re.I)
NOT_AFTER = re.compile(r'\A\s*per\b|\A(?:\s*(?:to|and)\s*\$?\d\.\d+\$?\s*times)|\A\$?\s*(?:cm\b|pt\b|s\b|seconds|GB|MB|radian|times\b|\\times|N\b|\$?N\$)', re.I)
DIFF_BEFORE = re.compile(r'(\bby\s+(?:about\s+|at most\s+|up to\s+)?\$?\Z|within\s+(?:about\s+)?\$?(?:\\pm)?\s*\Z|margins?\s+(?:of\s+)?(?:\$\\pm)?\$?\Z|'
                         r'\bgaps?\b[^.;]{0,25}\Z|\bleads?\b[^.;]{0,35}\Z|differ[^.;]{0,25}\Z|at most\s+\$?\Z|exceeds?[^.;]{0,12}\Z|inside\s+\$?(?:\\pm)?\s*\Z|'
                         r'between\s+\$?\Z|of up to\s+\$?\Z|changes?\s+(?:of|by)[^.;]{0,6}\Z|moved by[^.;]{0,6}\Z|less than\s+\$?\Z|more than\s+\$?\Z|'
                         r'(?:above|below|ahead|behind|higher|lower|gain|loss|loses|falls?|rises?|narrows?|widens?)[^.;]{0,40}\(\s*\$?\Z|'
                         r'(?:falls?|rises?|drops?|grows?|gains?) (?:by |to )?\$?\Z)', re.I)
DIFF_AFTER = re.compile(r'\A[^.;]{0,30}?\b(below|above|lower|higher|ahead|behind|apart|accuracy points|points|margins?)\b', re.I)
LEVEL_BEFORE = re.compile(r'(F1|F\$_1\$|AUC|accuracy|score)\s+(?:of\s+)?(?:about\s+)?\$?\Z|reach(?:es)?\s+\$?\Z|gives\s+\$?\Z', re.I)
ENV = re.compile(r'\\begin\{(equation|align|tikzpicture|gather|multline)\*?\}.*?\\end\{\1\*?\}', re.S)


def active_mask(t):
    """True for characters in text that may be converted (not in a comment line, a displayed formula or a picture)."""
    ok = [True] * len(t)
    for m in ENV.finditer(t):
        for i in range(m.start(), m.end()):
            ok[i] = False
    pos = 0
    for line in t.split('\n'):
        if line.lstrip().startswith('%') or '\\url{' in line and False:
            for i in range(pos, pos + len(line)):
                ok[i] = False
        pos += len(line) + 1
    for m in re.finditer(r'\\(?:url|label|ref|cite[pt]?|includegraphics|pct|pcn|pts|ptsu|input)\s*(?:\[[^\]]*\])?\{[^}]*\}(?:\{[^}]*\})*', t):
        for i in range(m.start(), m.end()):
            ok[i] = False
    return ok


# a value of p, g, |r|, R^2, beta, gamma or C written as a relation is not a proportion (p<0.05 stays 0.05)
RELBEFORE = re.compile(r'(?:\bp|\$p|\bg|\$g|\|r\||R\^2|\\beta|\\gamma|\$C|\bC)\s*\$?\s*(?:<|>|=|\\le\w*|\\ge\w*|\\approx)\s*\$?\s*\Z|test[^.;]{0,90}below\s*\Z|expected below\s*\Z')


def convert_text(t, name, log):
    flat = t.replace('\n', ' ')
    ok = active_mask(t)
    toks = [m for m in TOKEN.finditer(t) if ok[m.start()]]
    edits = []          # (start, end, replacement)
    k, last_diff_end = 0, -10 ** 9
    while k < len(toks):
        m = toks[k]
        before, after = flat[max(0, m.start() - 60):m.start()], flat[m.end():m.end() + 40]
        run = [m]
        while k + len(run) < len(toks):
            nxt = toks[k + len(run)]
            if SEP.match(flat[run[-1].end():nxt.start()]) and not NOT_NEAR.search(flat[max(0, nxt.start() - 40):nxt.start()]):
                run.append(nxt)
            else:
                break
        last_after = flat[run[-1].end():run[-1].end() + 40]
        lineno = t.count('\n', 0, m.start()) + 1
        ctx = (before[-32:] + '[[' + ' '.join(r.group(1) for r in run) + ']]' + last_after[:22])
        if NOT_NEAR.search(before) or NOT_AFTER.search(after) or NOT_AFTER.search(last_after) or RELBEFORE.search(before):
            log.append(('%s:%d' % (name, lineno), 'kept', m.group(1), ctx))
            k += len(run)
            continue
        signed = any(SIGN.search(flat[max(0, r.start() - 6):r.start()]) for r in run)
        between = flat[last_diff_end:m.start()] if m.start() - last_diff_end < 45 else '.'
        inherit = '.' not in between and ';' not in between and not LEVEL_BEFORE.search(before)
        diff = signed or bool(DIFF_BEFORE.search(before)) or bool(DIFF_AFTER.search(last_after)) or inherit
        if LEVEL_BEFORE.search(before) and not signed:
            diff = False
        units_present = bool(re.match(r'\A\$?\s*(?:accuracy |F1 |AUC )?(?:percentage )?points\b', last_after))
        for j, r in enumerate(run):
            a, b = r.group(1), shift(r.group(1))
            end = r.end()
            if not diff:
                rep = '\\pct{%s}{%s}' % (a, b)
            elif j < len(run) - 1 or units_present:
                rep = '\\pcn{%s}{%s}' % (a, b)
            else:
                mm = METRIC.match(t, r.end())
                mmf = METRIC.match(flat, r.end())
                if mmf and not mmf.group(1) and t[r.end()] == ' ':
                    rep = '\\ptsu{%s}{%s}{%s}' % (a, b, mmf.group(2))
                    end = mmf.end()
                elif mmf and mmf.group(1) and t[r.end()] == '$' and t[r.end() + 1] in ' ~':
                    rep = '\\pcn{%s}{%s}' % (a, b)
                    edits.append((mmf.end() - len(mmf.group(2)), mmf.end(), '\\ptsw{%s}' % mmf.group(2)))
                elif t[r.end():r.end() + 1] == '$':
                    rep = '\\pts{%s}{%s}' % (a, b)
                else:
                    rep = '\\pts{%s}{%s}' % (a, b)
            edits.append((r.start(), end, rep))
            last_diff_end = end if diff else last_diff_end
        log.append(('%s:%d' % (name, lineno), 'diff' if diff else 'level', ' '.join(r.group(1) for r in run), ctx))
        k += len(run)
    out, pos = [], 0
    for s, e, rep in sorted(edits):
        out.append(t[pos:s]); out.append(rep); pos = e
    out.append(t[pos:])
    return ''.join(out)


# ---------------------------------------------------------------- generated tables
SKIPHEAD = re.compile(r'\$p\$|\bp\b|p\$|Holm|adjust|\$C\$|cosine|slope|R\^2|error|time|ratio|speed|GPU|memory|'
                      r'\bs\)|seconds|\bN\b|\$N\$|rows|seeds ahead|seeds\b(?! \d)|cells|draws|\$q\$|qubits|units|count|Spearman|correl|rank|\\sigma|bandwidth|width|'
                      r'\$g\$|\bg\(|\$g\(|\$g_|s_\{?Q|s_\{|\$s\$|\|r\||lower bound|overlap|Jaccard|off-diag|kernel entr|mean entry|geometric|'
                      r'\\%\s*\Z|%\s*\Z|percent', re.I)
# a column whose header is the hyperparameter itself ($\beta$, $\gamma$) holds its values; a header that only names a model by its
# bandwidth ("QSVM, $\beta=0.25$") holds proportions (fix of 24 Nov 2026: such columns had been left in decimals)
CELLWIDE = re.compile(r'(?<![\d.\w\\=])(?<!\\pcn\{)(?<!\\pct\{)(?<!\\pts\{)([01]\.\d{2,5})(?![\d.]|\$?\\times)')     # a share may exceed 1
HYPERHEAD = re.compile(r'\A[^A-Za-z]*\$?\\(?:beta|gamma)\$?[^A-Za-z]*\Z')
CELLNUM = re.compile(r'(?<![\d.\w\\=])(?<!\\pcn\{)(?<!\\pct\{)(?<!\\pts\{)(0\.\d{2,5}|1\.0{2,5})(?![\d.]|\$?\\times)')


def _split_cells(row):
    """Split a tabular row at top-level & (not inside braces)."""
    out, depth, cur = [], 0, ''
    i = 0
    while i < len(row):
        c = row[i]
        if c == '\\' and i + 1 < len(row):
            cur += row[i:i + 2]; i += 2; continue
        if c == '{':
            depth += 1
        elif c == '}':
            depth -= 1
        if c == '&' and depth == 0:
            out.append(cur); cur = ''
        else:
            cur += c
        i += 1
    out.append(cur)
    return out


def _span(cell):
    m = re.search(r'\\multicolumn\{(\d+)\}', cell)
    return int(m.group(1)) if m else 1


def _split_rows(body):
    """Split a tabular body at top-level \\\\ (not inside braces, e.g. not inside \\shortstack)."""
    out, depth, cur, i = [], 0, '', 0
    while i < len(body):
        if body.startswith('\\\\', i) and depth == 0:
            out.append(cur); cur = ''; i += 2; continue
        c = body[i]
        if c == '\\' and i + 1 < len(body):
            cur += body[i:i + 2]; i += 2; continue
        depth += (c == '{') - (c == '}')
        cur += c
        i += 1
    out.append(cur)
    return out


def table_body(body):
    """Proportions of a generated tabular body in percent (\\pcn: the unit is named in the table note). A column is left
    alone when its own header (the lowest header row with text in that column) names a p value, a count, a size, a time
    or another quantity that is not a proportion. Returns (body, number of values converted)."""
    rows = _split_rows(body)
    heads, head_done, n, out = collections.defaultdict(list), False, 0, []
    for r in rows:
        cells = _split_cells(r)
        if not head_done and '\\midrule' in r:
            head_done = True
            pre, _, r_after = r.partition('\\midrule')
            if not r_after.strip() or '&' not in r_after:
                out.append(r)
                continue
        col, new = 0, []
        for c in _split_cells(r):
            w = _span(c)
            if not head_done:
                txt = re.sub(r'\\(?:multicolumn|multirow)\{[^}]*\}\{[^}]*\}', '', c).strip()
                if txt:
                    for k in range(col, col + w):
                        heads[k].append(txt)
                new.append(c)
            else:
                hd = heads[col][-1] if heads.get(col) else ''
                if SKIPHEAD.search(hd) or HYPERHEAD.search(hd) or re.search(r'\\beta|\\gamma|\$p|Holm', c):
                    new.append(c)
                else:
                    c2, k = (CELLWIDE if re.search(r'share', hd, re.I) else CELLNUM).subn(lambda m: '\\pcn{%s}{%s}' % (m.group(1), shift(m.group(1))), c)
                    n += k
                    new.append(c2)
            col += w
        out.append('&'.join(new))
    return '\\\\'.join(out), n


NOTE = 'Proportions in percent; differences in percentage points.'


if __name__ == '__main__':
    if sys.argv[1] == 'shift':
        print(shift(sys.argv[2])); sys.exit(0)
    log = []
    for p in [x for x in sys.argv[2:] if not x.startswith('--')]:
        t = open(p, encoding='utf-8').read()
        n = convert_text(t, p.split('/')[-1], log)
        if '--dry' not in sys.argv and n != t:
            open(p, 'w', encoding='utf-8').write(n)
    for w, k, a, c in log:
        print('%s\t%s\t%s\t%s' % (w, k, a, c))
