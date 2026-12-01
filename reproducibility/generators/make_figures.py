#!/usr/bin/env python3
"""Figures of the paper, as vector PDF, from the aggregate files in data/ only, and the
provenance table of the supplementary document.

  python make_figures.py            write figures/fig_*.pdf and sections/B_provenance_table.tex
  python make_figures.py --png DIR  also write a PNG preview of each figure into DIR
  python make_figures.py --only bands,favourable
  python make_figures.py --only provenance

The provenance table lists every table and figure that the section files input, with the result
folders and the commits of the code repository behind it. It is built from the comment header of
each table file (written by build_tables.py), data/MANIFEST.csv and FIG_DATA below, so rerun this script after a
table or figure is added to a section. The caption text of each figure is in figures/fig_*.tex.

Every input is a file listed in data/MANIFEST.csv (a copy of a tracked aggregate file of the code
repository; sync_data.py keeps the copies equal to their sources). Nothing else is read. The script
computes no new statistic except three descriptive ones, each stated in the caption of its figure:
the 90\\% t interval over ten seeds of a lead on engineered labels, from the original mean and
standard deviation (fig_favourable panels a and b, fig_overview last block); the lead by number of
qubits at the last stage of the perceptron widening with its 90\\% t interval over 20 seeds,
from the file with one row per unit (fig_favourable panel c; the same means as the table of the
lead by number of qubits); and the differences of plotted means printed in panel a of fig_overview.

Style, the same in every figure: one font (DejaVu Sans) at 8 to 9.5 pt at print size, Okabe-Ito
colours (safe for the common colour-vision deficiencies) with a second encoding beside colour
everywhere (marker shape for the encoder; filled, open or half-filled markers and solid or dashed
lines for the second factor), so every figure reads in grey scale. Every figure is drawn on a canvas
of exactly the text width (6.5 in) and saved without cropping, so the type sizes are those of the
printed page. Before a figure is saved the script checks that no text leaves the canvas and that no
two texts overlap, and stops with an error if one does. Needs numpy, pandas and matplotlib.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('QML_PAPER_DATA', os.path.join(HERE, 'data'))
OUT = os.environ.get('QML_PAPER_FIGURES', os.path.join(HERE, 'figures'))

WIDTH = 6.5            # text width of the page, inches; every figure is exactly this wide
INK, MUTED, GRID = '#222222', '#666666', '#DDDDDD'
BAND = '#EFEFEF'       # shaded margin
STRIPE = '#F6F6F6'     # alternate rows
BLUE, VERMILLION, GREEN, PURPLE = '#0072B2', '#D55E00', '#009E73', '#CC79A7'
T90_10 = 1.8331129     # 95th percentile of Student t with 9 degrees of freedom
T90_20 = 1.7291328     # 95th percentile of Student t with 19 degrees of freedom
FS, FS_TICK, FS_NOTE, FS_TITLE = 9.0, 8.5, 8.0, 9.5      # type sizes in points, at print size

# Encoder names as printed in the tables of the paper.
ENC = {'medsiglip-448': 'MedSigLIP', 'medsiglip': 'MedSigLIP', 'medsiglip-448-v2': 'MedSigLIP',
       'medsiglip-v2': 'MedSigLIP', 'rad-dino': 'RAD-DINO', 'vit-patch32-cls': 'ViT-B/32',
       'vit-b32-timm': 'ViT-B/32 (timm)'}
ENC_COL = {'MedSigLIP': BLUE, 'RAD-DINO': VERMILLION, 'ViT-B/32': GREEN, 'ViT-B/32 (timm)': GREEN}
ENC_MRK = {'MedSigLIP': 'o', 'RAD-DINO': 's', 'ViT-B/32': '^', 'ViT-B/32 (timm)': '^'}

FMAPS = [('bsp_b1', r'BPS circuit, $\beta=1$'),
         ('bsp_b0.5', r'BPS circuit, $\beta=1/2$'),
         ('bsp_b0.25', r'BPS circuit, $\beta=1/4$'),
         ('bsp_r2', 'BPS circuit, two repetitions'),
         ('bsp_r3', 'BPS circuit, three repetitions'),
         ('proj_bsp', 'Projected BPS kernel'),
         ('zz_r1_b1', r'ZZ map, one repetition, $\beta=1$'),
         ('zz_r1_b0.5', r'ZZ map, one repetition, $\beta=1/2$'),
         ('zz_r2_b1', r'ZZ map, two repetitions, $\beta=1$'),
         ('zz_r2_b0.5', r'ZZ map, two repetitions, $\beta=1/2$'),
         ('hwe_r2_b1', r'Hardware-efficient, two repetitions, $\beta=1$'),
         ('hwe_r2_b0.5', r'Hardware-efficient, two repetitions, $\beta=1/2$')]

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': FS, 'axes.titlesize': FS_TITLE, 'axes.labelsize': FS,
    'xtick.labelsize': FS_TICK, 'ytick.labelsize': FS_TICK, 'legend.fontsize': FS_TICK, 'axes.linewidth': 0.6,
    'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': MUTED,
    'ytick.color': MUTED, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5,
    'ytick.major.size': 2.5, 'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.2,
    'lines.markersize': 4.5, 'legend.frameon': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.bbox': 'standard', 'axes.titlelocation': 'left', 'axes.titlepad': 4.0,
    'mathtext.default': 'regular', 'legend.borderaxespad': 0.0, 'legend.borderpad': 0.0,
    'legend.handletextpad': 0.3, 'legend.columnspacing': 1.3, 'legend.labelspacing': 0.35})

PROBLEMS = []          # layout problems found by audit(); the script exits with 1 if there is one


def rd(name):
    return pd.read_csv(os.path.join(DATA, name))


def grid(ax, axis='y'):
    ax.grid(True, axis=axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------------------------
# Layout in inches on a canvas of the text width, and the check of the finished canvas
# ---------------------------------------------------------------------------------------------
def canvas(height):
    return plt.figure(figsize=(WIDTH, height))


def axes_in(fig, left, top, width, height):
    """Axes placed in inches: left edge from the left of the canvas, upper edge from its top."""
    H = fig.get_size_inches()[1]
    return fig.add_axes([left / WIDTH, 1 - (top + height) / H, width / WIDTH, height / H])


def fx(inches):
    return inches / WIDTH


def fy(fig, inches_from_top):
    return 1 - inches_from_top / fig.get_size_inches()[1]


def panel_title(fig, left, top, letter, text, size=FS_TITLE):
    """Title of a panel: bold letter, then the title, left edge and upper edge in inches."""
    if letter:
        t = fig.text(fx(left), fy(fig, top), letter, fontweight='bold', fontsize=size, ha='left', va='top')
        fig.canvas.draw()
        w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi + 0.09
    else:
        w = 0.0
    fig.text(fx(left + w), fy(fig, top), text, fontsize=size, ha='left', va='top', linespacing=1.15)


def _texts(fig):
    """Every text that is drawn: titles, axis labels, tick labels inside the view, annotations, legends."""
    out = []
    for t in fig.texts:
        out.append(t)
    for lg in fig.legends:
        out += list(lg.get_texts())
    for ax in fig.axes:
        out += [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label, ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text()]
        out += list(ax.texts)
        if ax.get_legend() is not None:
            out += list(ax.get_legend().get_texts())
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            pad = 1e-9 * max(1.0, abs(hi - lo))
            for tick in axis.get_major_ticks():
                if lo - pad <= tick.get_loc() <= hi + pad and tick.label1.get_visible():
                    out.append(tick.label1)
    return [t for t in out if t.get_visible() and t.get_text().strip()]


def audit(fig, name):
    """No text may leave the canvas and no two texts may overlap (half a point of tolerance)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    tol = 0.5 * fig.dpi / 72.0
    boxes = []
    for t in _texts(fig):
        bb = t.get_window_extent(r)
        if bb.width <= 0 or bb.height <= 0:
            continue
        label = ' '.join(t.get_text().split())[:48]
        if bb.x0 < -tol or bb.y0 < -tol or bb.x1 > W + tol or bb.y1 > H + tol:
            PROBLEMS.append('%s: text leaves the canvas: "%s" (%.2f to %.2f in of %.2f wide, %.2f to %.2f in of %.2f high)'
                            % (name, label, bb.x0 / fig.dpi, bb.x1 / fig.dpi, W / fig.dpi, bb.y0 / fig.dpi, bb.y1 / fig.dpi, H / fig.dpi))
        boxes.append((label, bb))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            if a.x0 < b.x1 - tol and b.x0 < a.x1 - tol and a.y0 < b.y1 - tol and b.y0 < a.y1 - tol:
                PROBLEMS.append('%s: texts overlap: "%s" and "%s"' % (name, boxes[i][0], boxes[j][0]))
    return len(boxes)


# ---- Percent presentation (owner decision of 24 Nov 2026). The data stay in decimals; every axis whose label names a
#      proportion metric (F1, AUC, accuracy, a lead, a difference or a share) gets tick labels times 100 and its unit, and
#      numbers of two to four decimals in annotations and panel titles are printed times 100 (a difference followed by
#      F1 or AUC gets "points"). Axes of counts, qubits, shots, rows or kernel values are left alone.
import re  # noqa: E402
_PROP = re.compile(r'F1|AUC|accuracy|Lead in|Difference in|Share of|minus', re.I)
_NONPROP = re.compile(r'Number of qubits|Training rows|Shots per|Mean off-diagonal|qubit', re.I)
_PDIFF = re.compile(r'Difference|Lead|minus|Change', re.I)
_PNUM = re.compile(r'(?<![\w.])(0\.\d{2,4})(?![\d])( AUC| F1)?')


def _pshift(a):
    i_, f_ = a.split('.')
    f_ = f_ + '0' * max(0, 2 - len(f_))
    ip = (i_ + f_[:2]).lstrip('0') or '0'
    return ip + ('.' + f_[2:] if f_[2:] else '')


def _percentify(fig):
    from matplotlib.ticker import FuncFormatter
    fmt = FuncFormatter(lambda v, p: ('%g' % round(100 * v, 6)).replace('-', '\N{MINUS SIGN}'))
    for ax in fig.axes:
        for axis, lab in ((ax.xaxis, ax.get_xlabel()), (ax.yaxis, ax.get_ylabel())):
            if lab and _PROP.search(lab) and not _NONPROP.search(lab) and 'percent' not in lab and 'points' not in lab:
                if axis.get_scale() == 'linear':
                    axis.set_major_formatter(fmt)
                unit = ' (points)' if _PDIFF.search(lab) else ' (%)'
                for a_, b_ in (('Difference in test F1', 'F1 difference'), ('Difference in test AUC', 'AUC difference'),
                               ('Difference in test accuracy', 'Accuracy difference'), ('Lead in test accuracy', 'Lead in accuracy')):
                    lab = lab.replace(a_, b_)
                first, sep, rest = lab.partition('\n')
                axis.label.set_text(first + unit + sep + rest)
    # panels that share one axis label written on another panel (Figure 2b to d): same units as their labelled sibling
    for which in ('x', 'y'):
        done = [ax for ax in fig.axes if (ax.get_xlabel() if which == 'x' else ax.get_ylabel()).endswith(('(points)', '(%)')) or
                '(points)' in (ax.get_xlabel() if which == 'x' else ax.get_ylabel()).split('\n')[0]]
        if done:
            for ax in fig.axes:
                lab = ax.get_xlabel() if which == 'x' else ax.get_ylabel()
                lim = ax.get_xlim() if which == 'x' else ax.get_ylim()
                axis = ax.xaxis if which == 'x' else ax.yaxis
                if not lab and not getattr(ax, '_no_tick_labels', False) and axis.get_scale() == 'linear' and max(abs(lim[0]), abs(lim[1])) <= 1.5 and any(
                        (d.get_position().y0 if which == 'x' else d.get_position().x0) != 0 for d in done):
                    fm_ = axis.get_major_formatter()     # an axis whose tick labels were removed on purpose keeps none
                    if not (type(fm_).__name__ == 'FixedFormatter' and not any(getattr(fm_, 'seq', []))):
                        axis.set_major_formatter(fmt)
    texts = list(fig.texts) + [t for ax in fig.axes for t in ax.texts]
    for t in texts:
        s = t.get_text()
        s2 = s.replace('below 0.01', 'below 1%')
        # a threshold (below 0.001, < 0.001) is a kernel value, not a proportion: it keeps its decimal
        s2 = _PNUM.sub(lambda m: m.group(0) if re.search(r'(below|<|threshold|entries)\s*$', m.string[max(0, m.start() - 12):m.start()]) else (_pshift(m.group(1)) + ((m.group(2) + ' points') if m.group(2) else '')), s2)
        if s2 != s:
            t.set_text(s2)


def save(fig, name, png):
    _percentify(fig)
    n = audit(fig, name)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + '.pdf'), metadata={'Author': '', 'Creator': '', 'Producer': '', 'Title': name,
                                                             'CreationDate': None, 'ModDate': None})
    if png:
        os.makedirs(png, exist_ok=True)
        fig.savefig(os.path.join(png, name + '.png'), dpi=200)
    w, h = fig.get_size_inches()
    plt.close(fig)
    print('wrote %s.pdf (%.2f x %.2f in, %d texts checked)' % (name, w, h, n))


def point(ax, x, y, lo, hi, color, marker, filled, horizontal=True, ms=4.5, z=3):
    """One estimate with its interval. filled: True, False (open marker) or 'half' (left half filled)."""
    kw = dict(marker=marker, color=color, markersize=ms, zorder=z + 1, linestyle='none', markeredgewidth=0.9)
    if filled == 'half':
        kw.update(fillstyle='left', markerfacecolor=color, markerfacecoloralt='white')
    else:
        kw.update(markerfacecolor=color if filled else 'white')
    if horizontal:
        ax.plot([lo, hi], [y, y], color=color, linewidth=1.2, zorder=z, solid_capstyle='butt')
    else:
        ax.plot([x, x], [lo, hi], color=color, linewidth=1.2, zorder=z, solid_capstyle='butt')
    ax.plot([x], [y], **kw)


def handle(marker, color, filled=True, label='', ls='none', ms=4.5):
    kw = dict(marker=marker, color=color, linestyle=ls, markersize=ms, markeredgewidth=0.9, label=label)
    if filled == 'half':
        kw.update(fillstyle='left', markerfacecolor=color, markerfacecoloralt='white')
    else:
        kw.update(markerfacecolor=color if filled else 'white')
    return Line2D([], [], **kw)


def top_legend(fig, handles, top, ncol, left=None, **kw):
    """Legend in the head of the canvas: upper edge in inches from the top, centred unless a left edge is given."""
    if left is None:
        return fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, fy(fig, top)), ncol=ncol, **kw)
    return fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(fx(left), fy(fig, top)), ncol=ncol, **kw)


FLOOR = 1e-12          # smaller kernel means are drawn at this value
QLAB = ['20', '24', '28', '32', '48', '64', '96', '128', '256', '512', 'full']
QTICK = QLAB[:-1] + ['768 or\n1,152']       # the last count is one qubit per embedding dimension: 1,152 for MedSigLIP, 768 for the other two
SCALE_ENC = ['medsiglip-448', 'rad-dino', 'vit-patch32-cls']


# ---------------------------------------------------------------------------------------------
# Engineered labels: lead of the two-repetition map by stage of the analysis and by number of qubits
# ---------------------------------------------------------------------------------------------
STAGES = ['Original\nanalysis', 'Wider\nSVM grids', 'Retuned\nmodels', 'Perceptron\nwidened']


def lead_by_stage():
    """Lead of the two-repetition map over the best classical model at four stages of the analysis.
    Returns {stage index: {(encoder, seed set): (mean, sd)}}; seed sets s0-9, s10-19 (ten seeds) and s0-19."""
    m = rd('fv_map_level.csv')
    m = m[(m['label'] == 'huang') & (m['quantum_arm'] == 'q_tuned') & (m['metric'] == 'acc') & (m['comparator'] == 'bestpooled') & (m['variant'] == 'bsp_r2')]
    with open(os.path.join(DATA, 'wg_decision.json')) as f:
        used = int(json.load(f)['stage_used'])
    w = rd('wg_map_level.csv')
    w = w[(w['stage'] == used) & (w['metric'] == 'acc') & (w['comparator'] == 'bestpooled') & (w['variant'] == 'bsp_r2')]
    c = rd('cmp_contrasts.csv')
    c = c[(c['quantum_arm'] == 'q_svm') & (c['comparator'] == 'best_enlarged')]
    p = rd('mlp_contrasts.csv')
    p = p[(p['stage'] == 'stage 4') & (p['comparator'] == 'best_classical')]
    out = {}
    for k, frame in enumerate((m, w, c, p)):
        out[k] = {}
        for e in ('medsiglip-448-v2', 'rad-dino'):
            for s, n in (('s0-9', 10), ('s10-19', 10), ('s0-19', 20)):
                r = frame[(frame['model'] == e) & (frame['seedset'] == s)]
                assert len(r) == 1 and int(r.iloc[0]['n_seeds']) == n, (k, e, s, len(r))
                out[k][(e, s)] = (float(r.iloc[0]['delta_mean']), float(r.iloc[0]['delta_sd']))
    return out


def lead_by_qubits():
    """Lead at the last stage of the perceptron widening by number of qubits: quantum kernel SVM minus the best
    classical model of that stage, one unit per seed, mean and 90\\% t interval over the 20 seeds."""
    u = rd('mlp_per_seed.csv')[['model', 'variant', 'q', 'seed', 'q_svm_acc', 's4_best_acc']].copy()
    assert len(u) == 200 and set(u['variant']) == {'bsp_r2'}
    u['d'] = u['q_svm_acc'] - u['s4_best_acc']
    out = {}
    for (e, q), g in u.groupby(['model', 'q']):
        assert len(g) == 20 and sorted(g['seed']) == list(range(20)), (e, q)
        h = T90_20 * g['d'].std(ddof=1) / np.sqrt(20)
        out[(e, int(q))] = (g['d'].mean(), g['d'].mean() - h, g['d'].mean() + h)
    return out



# ---------------------------------------------------------------------------------------------
# Direction cues and margin bands, the same in every figure
# ---------------------------------------------------------------------------------------------
LW = 1.4                # weight of data lines, points
Q_AHEAD, C_AHEAD = 'quantum ahead', 'classical ahead'


def xcues(ax, left=C_AHEAD, right=Q_AHEAD, drop=17, at=0.0):
    """Direction cues of a horizontal difference axis, on a line under the tick labels, on either side of the zero line."""
    kw = dict(xycoords=('data', 'axes fraction'), textcoords='offset points', va='top', fontsize=FS_NOTE, color=MUTED, annotation_clip=False)
    ax.annotate('\N{LEFTWARDS ARROW} ' + left, (at, 0), xytext=(-4, -drop), ha='right', **kw)
    ax.annotate(right + ' \N{RIGHTWARDS ARROW}', (at, 0), xytext=(4, -drop), ha='left', **kw)


def ycues(ax, up=Q_AHEAD, down=C_AHEAD, x=0.015):
    """Direction cues at the two ends of a vertical difference axis, inside the panel."""
    kw = dict(transform=ax.transAxes, fontsize=FS_NOTE, color=MUTED, ha='left' if x < 0.5 else 'right')
    ax.text(x, 0.975, '\N{UPWARDS ARROW} ' + up, va='top', **kw)
    ax.text(x, 0.025, '\N{DOWNWARDS ARROW} ' + down, va='bottom', **kw)


def zero(ax, horizontal_axis=True):
    (ax.axvline if horizontal_axis else ax.axhline)(0, color=INK, linewidth=0.9, zorder=1)


# ---------------------------------------------------------------------------------------------
# Overview: what the study shows at a glance, four tiles in the order of the abstract
# ---------------------------------------------------------------------------------------------
S5_ROWS = [('ins', 'Insurance type'), ('pe', 'Pleural effusion'), ('sd', 'Support devices'), ('mnist_parity', 'MNIST'),
           ('fmnist_parity', 'Fashion-MNIST'), ('covtype_c2', 'Covertype'), ('higgs', 'HIGGS'), ('adult', 'Adult')]


def fig_overview(png):
    fam = {'s0': rd('xh_family.csv').set_index('family'), 's1': rd('xo_family.csv').set_index('family')}
    rows_a = [('B1', 'Linear SVM,\nclass weights'), ('B2', 'RBF SVM,\nclass weights'), ('B3', 'RBF SVM, tuned'),
              ('C-pooled', 'Best tuned classical\nmodel, full embedding')]
    s5 = rd('s5_primary.csv')
    assert len(s5) == 11 and s5['equivalent'].all() and s5['q_chosen'].max() == 16
    Q = lead_by_qubits()
    last = lead_by_stage()[3]
    xs = rd('xs_summary.csv')
    xs = xs[xs['prep'] == 'train_only'].copy()
    xs['q_label'] = xs['q_label'].astype(str)

    La, wa = 1.50, 1.56                         # label column and width of the left tiles, inches
    Lb = La + wa + 1.52
    wb = WIDTH - Lb - 0.24
    T1, h1 = 0.50, 1.52                         # upper edge and height of the upper tiles
    T2 = T1 + h1 + 1.18
    h2 = 1.45
    H = T2 + h2 + 1.02
    fig = canvas(H)

    # ---- a: the matched comparison on the insurance label
    ax = axes_in(fig, La, T1, wa, h1)
    for i, (key, _) in enumerate(rows_a):
        if i == 3:
            ax.axhspan(i - 0.5, i + 0.5, color=STRIPE, zorder=0)
        for s, dy, filled in (('s0', -0.17, True), ('s1', 0.17, False)):
            r = fam[s].loc[key]
            point(ax, r['mean_delta'], i + dy, r['two_lo90'], r['two_hi90'], INK, 'D', filled, ms=4.6)
    zero(ax)
    ax.set_yticks(range(len(rows_a)))
    ax.set_yticklabels([lab for _, lab in rows_a], color=INK, linespacing=1.1)
    ax.set_ylim(len(rows_a) - 0.5, -0.5)
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(-0.066, 0.026)
    ax.set_xticks([-0.06, -0.03, 0])
    ax.set_xticklabels(['\N{MINUS SIGN}0.06', '\N{MINUS SIGN}0.03', '0'])
    ax.set_xlabel('Difference in test F1', labelpad=15)
    xcues(ax)
    grid(ax, 'x')
    panel_title(fig, 0.06, 0.05, 'a', 'Insurance label: no difference from class-\nweighted SVMs, behind the best tuned model'.replace('Insurance label: no difference from class-\nweighted SVMs, behind the best tuned model', 'Insurance label: no difference after Holm from\nclass-weighted SVMs, best tuned model ahead'))

    # ---- b: the most training rows, 11 primary contrasts against a tuned RBF SVM
    bx = axes_in(fig, Lb, T1, wb, h1)
    bx.axvspan(-0.005, 0.005, color=BAND, zorder=0)
    enc5 = {'medsiglip': 'MedSigLIP', 'rad-dino': 'RAD-DINO'}
    for i, (lab, _) in enumerate(S5_ROWS):
        d = s5[s5['label'] == lab]
        if i < 3:
            assert sorted(d['encoder']) == ['medsiglip', 'rad-dino'], lab
            for e, dy in (('medsiglip', -0.17), ('rad-dino', 0.17)):
                r = d[d['encoder'] == e].iloc[0]
                point(bx, r['gap_auc'], i + dy, r['ci90_low'], r['ci90_high'], ENC_COL[enc5[e]], ENC_MRK[enc5[e]], True, ms=4.4)
        else:
            assert len(d) == 1 and d.iloc[0]['encoder'] == 'pub', lab
            r = d.iloc[0]
            point(bx, r['gap_auc'], i, r['ci90_low'], r['ci90_high'], MUTED, 'v', True, ms=4.6)
    bx.axhline(2.5, color=GRID, linewidth=0.8, zorder=1)
    zero(bx)
    bx.set_yticks(range(len(S5_ROWS)))
    bx.set_yticklabels([n for _, n in S5_ROWS], color=INK)
    bx.set_ylim(len(S5_ROWS) - 0.5, -0.5)
    bx.tick_params(axis='y', length=0)
    bx.set_xlim(-0.0066, 0.0066)
    bx.set_xticks([-0.005, 0, 0.005])
    bx.set_xticklabels(['\N{MINUS SIGN}0.005', '0', '0.005'])
    bx.set_xlabel('Difference in test AUC', labelpad=15)
    bx.text(0.0047, 5.5, 'margin\n\N{PLUS-MINUS SIGN}0.005', ha='right', va='center', fontsize=FS_NOTE, color=MUTED, linespacing=1.1)
    xcues(bx, left='RBF ahead')
    grid(bx, 'x')
    panel_title(fig, Lb - 1.22, 0.05, 'b', 'With the most training rows: equivalent\nto a tuned RBF SVM within 0.005 AUC')

    # ---- c: the lead on engineered labels by number of qubits
    cx = axes_in(fig, 0.72, T2, La + wa - 0.72, h2)
    qs = [4, 6, 8, 11, 16]
    for e, dx in (('medsiglip-448-v2', -0.10), ('rad-dino', 0.10)):
        name = ENC[e]
        cx.plot([i + dx for i in range(5)], [Q[(e, q)][0] for q in qs], color=ENC_COL[name], linewidth=LW, zorder=2)
        for i, q in enumerate(qs):
            mu, lo, hi = Q[(e, q)]
            point(cx, i + dx, mu, lo, hi, ENC_COL[name], ENC_MRK[name], True, horizontal=False, ms=4.6)
    zero(cx, False)
    cx.set_xticks(range(5))
    cx.set_xticklabels([str(q) for q in qs])
    cx.set_xlim(-0.5, 4.5)
    cx.set_ylim(-0.006, 0.056)
    cx.set_yticks([0, 0.02, 0.04])
    cx.set_yticklabels(['0', '0.02', '0.04'])
    cx.set_xlabel('Number of qubits')
    cx.set_ylabel('Lead in test accuracy')
    m20 = {e: last[(e, 's0-19')][0] for e in ('medsiglip-448-v2', 'rad-dino')}
    cx.text(-0.38, 0.0548, 'mean lead after both\ncontrols, in points', ha='left', va='top', fontsize=FS_NOTE, color=INK, linespacing=1.1)
    cx.text(-0.38, 0.0398, 'MedSigLIP %+.1f' % (100 * m20['medsiglip-448-v2']), ha='left', va='top', fontsize=FS_NOTE, color=BLUE)
    cx.text(-0.38, 0.0330, 'RAD-DINO %+.1f' % (100 * m20['rad-dino']), ha='left', va='top', fontsize=FS_NOTE, color=VERMILLION)
    cx.annotate('\N{UPWARDS ARROW} ' + Q_AHEAD, (1, 1), xycoords='axes fraction', xytext=(0, 3), textcoords='offset points', ha='right', va='bottom',
                fontsize=FS_NOTE, color=MUTED, annotation_clip=False)
    grid(cx)
    panel_title(fig, 0.06, T2 - 0.53, 'c', 'Engineered labels (not a clinical task):\nthe two-repetition map leads')

    # ---- d: the bandwidth rule removes the concentration of the kernel
    dx_ = axes_in(fig, Lb - 0.62, T2, wb + 0.62, h2)
    for e in SCALE_ENC:
        name = ENC[e]
        for beta, ls, filled in (('1', '-', True), ('1/sqrt(q/16)', '--', False)):
            d = xs[(xs['model'] == e) & (xs['beta_name'] == beta)].set_index('q_label').reindex(QLAB)
            assert d['frac_below_1e-3_mean'].notna().all() and (d['n_seeds'] == 10).all(), (e, beta)
            dx_.plot(range(len(QLAB)), d['frac_below_1e-3_mean'].values, linestyle=ls, color=ENC_COL[name], marker=ENC_MRK[name],
                     markerfacecolor=ENC_COL[name] if filled else 'white', markeredgewidth=0.9, markersize=4.4, linewidth=LW, zorder=3 if filled else 2)
    dx_.set_xticks(range(len(QLAB)))
    dx_.set_xticklabels(['20', '', '', '32', '', '64', '', '128', '', '', '768 or\n1,152'], linespacing=1.0)
    dx_.set_xlim(-0.5, len(QLAB) - 0.5)
    dx_.set_ylim(-0.06, 1.08)
    dx_.set_yticks([0, 0.5, 1])
    dx_.set_xlabel('Number of qubits', labelpad=1)
    dx_.set_ylabel('Share of kernel entries\nbelow 0.001')
    dx_.text(-0.3, 0.80, 'without the rule', ha='left', va='bottom', fontsize=FS_NOTE, color=INK)
    dx_.text(10.3, 0.07, 'with the rule:\nbelow 0.01', ha='right', va='bottom', fontsize=FS_NOTE, color=INK, linespacing=1.1)
    grid(dx_)
    panel_title(fig, Lb - 1.22, T2 - 0.53, 'd', 'The bandwidth rule removes kernel\nconcentration at every qubit count')

    hs = [handle('D', INK, True, 'all encoders, seeds 0 to 9', ms=4.6), handle('D', INK, False, 'all encoders, seeds 10 to 19', ms=4.6),
          handle('v', MUTED, True, 'public dataset', ms=4.6),
          handle('o', BLUE, True, 'MedSigLIP', ms=4.6), handle('s', VERMILLION, True, 'RAD-DINO', ms=4.6), handle('^', GREEN, True, 'ViT-B/32', ms=4.6)]
    fig.legend(handles=hs, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=3, columnspacing=1.6, handletextpad=0.15)
    save(fig, 'fig_overview', png)


# ---------------------------------------------------------------------------------------------
# From the unmatched pipeline to the three bands, seeds 0 to 9 and 10 to 19
# ---------------------------------------------------------------------------------------------
def fig_bands(png):
    cells = rd('a_cell_means.csv')
    assert (cells['classifier'] == 'qsvm_paper_unbal').sum() == 11
    msl = cells[cells['model'] == 'medsiglip-v2'].groupby('classifier')['f1_mean'].mean()
    steps = [('Unmatched: training-only kernel scaling', msl['qsvm_paper_unbal'] - msl['svm_linear_unbal']),
             ('Kernels fitted and scored on one scale', msl['qsvm_unbal'] - msl['svm_linear_unbal']),
             ('Class weights on both sides', msl['qsvm_bal'] - msl['svm_linear_bal'])]
    fam = {'s0': rd('xh_family.csv').set_index('family'), 's1': rd('xo_family.csv').set_index('family')}
    ba = rd('ba_family.csv')
    ba = ba[(ba['metric'] == 'f1') & (ba['family'] == 'A-rbf')].set_index('arm')
    # the same two-level interval as the table of the bands (seeds and test patients)
    rbf = {'s0': tuple(ba.loc['disc', ['mean_delta', 'two_lo90', 'two_hi90']]), 's1': tuple(ba.loc['holdout', ['mean_delta', 'two_lo90', 'two_hi90']])}
    panels = [
        ('b', 'No class weights: ahead of a linear SVM that predicts almost no positives,\nbehind an RBF SVM',
         [('A', 'Linear SVM, no class weights'), ('RBF', 'RBF SVM, no class weights')], (-0.08, 0.22)),
        ('c', 'Class weights on both sides: no difference after Holm correction',
         [('B1', 'Linear SVM, class weights'), ('B2', 'RBF SVM, class weights'), ('B3', 'RBF SVM, tuned')], (-0.0135, 0.0135)),
        ('d', 'Tuned models: equivalent on the same features (2-point margin), behind models\nthat read the full embedding',
         [('C-pca', 'Best of five tuned models, same features'), ('C-pooled', 'Best of ten tuned models, full embedding')], (-0.068, 0.031)),
    ]
    L, R, rowh = 2.72, 0.14, 0.25
    y = 0.50
    T0 = y + 0.24
    h0 = 3 * rowh
    y = T0 + h0 + 0.42
    tops, heights = [], []
    for _, title, rows, _ in panels:
        tops.append(y + (0.40 if '\n' in title else 0.24))
        heights.append((len(rows) + 0.1) * rowh)
        y = tops[-1] + heights[-1] + 0.42
    H = y + 0.34
    fig = canvas(H)

    # ---- a: the path from the unmatched pipeline, one number per step
    ax = axes_in(fig, L, T0, WIDTH - L - R, h0)
    for i, (lab, v) in enumerate(steps):
        ax.plot([0, v], [i, i], color=BLUE, linewidth=3.2, solid_capstyle='butt', zorder=2)
        ax.plot([v], [i], marker='o', color=BLUE, markersize=5.2, linestyle='none', zorder=3)
        ax.text(max(v, 0) + 0.012, i, ('+' if v >= 0 else '\N{MINUS SIGN}') + '%.3f' % abs(v), ha='left', va='center', fontsize=FS, color=INK)
    zero(ax)
    ax.set_yticks(range(3))
    ax.set_yticklabels([s[0] for s in steps], color=INK)
    ax.set_ylim(2.55, -0.55)
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(-0.04, 0.40)
    ax.set_xticks([0, 0.1, 0.2, 0.3])
    xcues(ax, left='linear SVM ahead')
    grid(ax, 'x')
    panel_title(fig, 0.06, T0 - 0.24, 'a', 'Matching scaling and class weights removes the lead over the linear SVM (MedSigLIP)')

    for (letter, title, rows, xlim), t, h in zip(panels, tops, heights):
        ax = axes_in(fig, L, t, WIDTH - L - R, h)
        for i, (key, lab) in enumerate(rows):
            for s, dy, filled in (('s0', -0.17, True), ('s1', 0.17, False)):
                if key == 'RBF':
                    m, lo, hi = rbf[s]
                    point(ax, m, i + dy, lo, hi, MUTED, 'D', filled, ms=4.6)
                else:
                    r = fam[s].loc[key]
                    point(ax, r['mean_delta'], i + dy, r['two_lo90'], r['two_hi90'], INK, 'o', filled, ms=4.8)
        zero(ax)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([lab for _, lab in rows], color=INK)
        ax.set_ylim(len(rows) - 0.45, -0.55)
        ax.tick_params(axis='y', length=0)
        ax.set_xlim(*xlim)
        if letter == 'd':
            ax.axvspan(-0.02, 0.02, color=BAND, zorder=0)        # the pre-specified 2-point margin of the equivalence test
        xcues(ax)
        grid(ax, 'x')
        panel_title(fig, 0.06, t - (0.40 if '\n' in title else 0.24), letter, title)
    ax.set_xlabel('Difference in mean test F1, insurance label: quantum kernel SVM minus the model of the row\n(each panel has its own scale)', labelpad=16, x=(WIDTH / 2 - L) / (WIDTH - L - R))
    hs = [handle('o', INK, True, 'seeds 0 to 9', ms=4.8), handle('o', INK, False, 'seeds 10 to 19', ms=4.8),
          handle('D', MUTED, True, 'descriptive contrast (filled: seeds 0 to 9; open: 10 to 19)', ms=4.6), handle('o', BLUE, True, 'mean over 11 qubit counts, seeds 0 to 9', ms=5.2)]
    fig.legend(handles=hs, loc='upper center', bbox_to_anchor=(0.5, fy(fig, 0.02)), ncol=2, columnspacing=1.6, handletextpad=0.15)
    save(fig, 'fig_bands', png)


def _fv():
    m = rd('fv_map_level.csv')
    return m[(m['label'] == 'huang') & (m['quantum_arm'] == 'q_tuned') & (m['metric'] == 'acc') & (m['comparator'] == 'bestpooled')]


SERIES = [('medsiglip-448-v2', 's0-9', True), ('medsiglip-448-v2', 's10-19', False), ('rad-dino', 's0-9', True), ('rad-dino', 's10-19', False)]


def fig_favourable(png, final_run=True):
    """Figure 3. Panel d is drawn from the final run on the insurance label (wide grids on both arms, the quantum grid extended
    until every edge was closed, rescaling fitted on the training rows); since 24 Nov 2026 this is the figure of the paper.
    final_run=False draws panel d from the first run, as the figure was until then (kept for the record, not written by default)."""
    m = _fv()
    La, R, rowh = 2.86, 0.10, 0.205
    Ta = 0.62                                                   # upper edge of panel a
    ha_ = len(FMAPS) * rowh
    Tb = Ta + ha_ + 0.60 + 0.52                                 # upper edge of the lower panels
    hb = 1.42
    H = Tb + hb + 0.47
    fig = canvas(H)

    # ---- panel a: twelve feature maps, one mark per encoder over the 20 seeds
    ax = axes_in(fig, La, Ta, WIDTH - La - R, ha_)
    r2 = [v for v, _ in FMAPS].index('bsp_r2')
    ax.axhspan(r2 - 0.5, r2 + 0.5, color='#FBF3E4', zorder=0)
    for i, (v, _) in enumerate(FMAPS):
        if i != r2 and i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color=STRIPE, zorder=0)
        for e, dy in (('medsiglip-448-v2', -0.17), ('rad-dino', 0.17)):
            r = m[(m['variant'] == v) & (m['model'] == e) & (m['seedset'] == 's0-19')]
            assert len(r) == 1 and int(r.iloc[0]['n_seeds']) == 20, (v, e, len(r))
            r = r.iloc[0]
            h = T90_20 * r['delta_sd'] / np.sqrt(20)
            name = ENC[e]
            point(ax, r['delta_mean'], i + dy, r['delta_mean'] - h, r['delta_mean'] + h, ENC_COL[name], ENC_MRK[name], 'half', ms=4.6)
    zero(ax)
    ax.set_yticks(range(len(FMAPS)))
    ax.set_yticklabels([n for _, n in FMAPS], color=INK)
    ax.get_yticklabels()[r2].set_fontweight('bold')
    ax.set_ylim(len(FMAPS) - 0.5, -0.5)
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(-0.03, 0.045)
    ax.set_xlabel('Difference in test accuracy, quantum kernel SVM minus best classical model', labelpad=15, x=(WIDTH / 2 - La + 0.6) / (WIDTH - La - R))
    xcues(ax)
    grid(ax, 'x')
    panel_title(fig, 0.06, Ta - 0.24, 'a', 'On labels engineered from each kernel, the two-repetition map has the largest lead')

    # ---- panel b: the two-repetition map by stage of the analysis
    S = lead_by_stage()
    Lb, wb = 0.72, 2.42
    bx = axes_in(fig, Lb, Tb, wb, hb)
    for (e, s, filled), dx in zip(SERIES, (-0.21, -0.07, 0.07, 0.21)):
        name = ENC[e]
        for k in range(4):
            mu, sd = S[k][(e, s)]
            h = T90_10 * sd / np.sqrt(10)
            point(bx, k + dx, mu, mu - h, mu + h, ENC_COL[name], ENC_MRK[name], filled, horizontal=False, ms=4.4)
    notes = []
    for e, off in (('medsiglip-448-v2', 1), ('rad-dino', -1)):
        name = ENC[e]
        mean20 = [S[k][(e, 's0-19')][0] for k in range(4)]
        xc = [k + 0.14 * (-1 if off > 0 else 1) for k in range(4)]   # centre of the two markers of the encoder
        bx.plot(xc, mean20, color=ENC_COL[name], linewidth=LW, zorder=2)
        notes.append((name, mean20[0], mean20[3]))
    # the means over the 20 seeds at the first and the last stage, written in the free upper right corner
    bx.text(3.44, 0.0672, 'mean of the 20 seeds,\nfirst and last stage', ha='right', va='top', fontsize=FS_NOTE, color=INK, linespacing=1.1)
    for j, (name, a, b) in enumerate(notes):
        bx.text(3.44, 0.0535 - 0.0066 * j, '%s +%.3f, +%.3f' % (name, a, b), ha='right', va='top', fontsize=FS_NOTE, color=ENC_COL[name])
    bx.text(-0.44, 0.0672, '\N{UPWARDS ARROW} ' + Q_AHEAD, ha='left', va='top', fontsize=FS_NOTE, color=MUTED)
    zero(bx, False)
    bx.set_xticks(range(4))
    bx.set_xticklabels(STAGES, color=INK, fontsize=FS_NOTE, linespacing=1.1)
    bx.tick_params(axis='x', length=0)
    bx.set_xlim(-0.5, 3.5)
    bx.set_ylim(-0.006, 0.069)
    bx.set_yticks([0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    bx.set_ylabel('Lead in test accuracy')
    grid(bx)
    panel_title(fig, 0.06, Tb - 0.44, 'b', 'Two repetitions: the lead narrows under\nthe controls and stays above zero')

    # ---- panel c: by number of qubits at the last stage
    Q = lead_by_qubits()
    Lc, wc = Lb + wb + 0.16, 1.24
    cx = axes_in(fig, Lc, Tb, wc, hb)
    qs = [4, 6, 8, 11, 16]
    for e, dx in (('medsiglip-448-v2', -0.11), ('rad-dino', 0.11)):
        name = ENC[e]
        cx.plot([i + dx for i in range(5)], [Q[(e, q)][0] for q in qs], color=ENC_COL[name], linewidth=LW, zorder=2)
        for i, q in enumerate(qs):
            mu, lo, hi = Q[(e, q)]
            point(cx, i + dx, mu, lo, hi, ENC_COL[name], ENC_MRK[name], 'half', horizontal=False, ms=4.4)
    zero(cx, False)
    cx.set_xticks(range(5))
    cx.set_xticklabels([str(q) for q in qs])
    cx.set_xlim(-0.5, 4.5)
    cx.set_ylim(*bx.get_ylim())
    cx.set_yticks(bx.get_yticks())
    cx.set_yticklabels([])
    cx._no_tick_labels = True     # _percentify() leaves this axis without tick labels
    cx.tick_params(axis='y', length=0)
    cx.set_xlabel('Number of qubits')
    cx.text(-0.42, 0.0672, '\N{UPWARDS ARROW} ' + Q_AHEAD, ha='left', va='top', fontsize=FS_NOTE, color=MUTED)
    grid(cx)
    panel_title(fig, Lc - 0.02, Tb - 0.44, 'c', 'It grows with the\nnumber of qubits')

    # ---- panel d: the same feature map on the insurance label
    Ld = Lc + wc + 0.28
    dx_ = axes_in(fig, Ld, Tb, WIDTH - Ld - R, hb)
    if final_run:
        # the final run: family level over 15 cells (three encoders, five qubit counts), test F1, the largest quantum grid of the
        # edge rule, rescaling fitted on the training rows; seeds 0 to 9, seeds 10 to 19 and all 20 seeds
        fin = rd('b2e_family_level.csv')
        fin = fin[(fin['metric'] == 'f1') & (fin['prep'] == 'train_only') & (fin['grid'] == 'k3j0')].set_index(['family', 'seeds_set'])
        for i, (key, lab) in enumerate((('W-rbf', 'minus tuned RBF SVM'), ('W-pool', 'minus best of ten\ntuned models'))):
            y0 = 0.0 + 5.2 * i
            dx_.text(-0.0585, y0, lab, ha='left', va='top', fontsize=FS_NOTE, color=INK, linespacing=1.1)
            for s, dy, filled, ns in (('s0_9', 2.2, True, 10), ('s10_19', 3.0, False, 10), ('pooled20', 3.8, 'half', 20)):
                r = fin.loc[(key, s)]
                assert int(r['n_cells']) == 15 and int(r['n_seeds']) == ns and r['first'] == 'r2_k3j0' and r['second'] == ('rbf_wide' if key == 'W-rbf' else 'best:pool')
                point(dx_, r['mean_delta'], y0 + dy, r['two_lo90'], r['two_hi90'], INK, 'D', filled, ms=4.4)
    else:
        fam = {'s0-9': rd('r2b_family.csv'), 's10-19': rd('r2b_hold_family.csv')}
        fam = {k: v[v['metric'] == 'f1'].set_index('family') for k, v in fam.items()}
        for i, (key, lab) in enumerate((('B6', 'minus tuned RBF SVM'), ('Ct-pooled', 'minus best of ten\ntuned models'))):
            y0 = 0.0 + 5.2 * i
            dx_.text(-0.0585, y0, lab, ha='left', va='top', fontsize=FS_NOTE, color=INK, linespacing=1.1)
            for s, dy, filled in (('s0-9', 2.5, True), ('s10-19', 3.5, False)):
                r = fam[s].loc[key]
                assert int(r['n_cells']) == 15 and int(r['n_seeds']) == 10 and r['first'] == 'r2_tuned'
                point(dx_, r['mean_delta'], y0 + dy, r['two_lo90'], r['two_hi90'], INK, 'D', filled, ms=4.4)
    zero(dx_)
    dx_.set_ylim(10.9, -0.5)
    dx_.set_yticks([])
    dx_.text(-0.0585, 10.7, '\N{LEFTWARDS ARROW} ' + C_AHEAD, ha='left', va='bottom', fontsize=FS_NOTE, color=MUTED)
    dx_.spines['left'].set_visible(False)
    dx_.set_xlim(-0.060, 0.012)
    dx_.set_xticks([-0.04, -0.02, 0.0])
    dx_.set_xticklabels(['\N{MINUS SIGN}0.04', '\N{MINUS SIGN}0.02', '0'])
    dx_.set_xlabel('Difference in test F1')
    grid(dx_, 'x')
    panel_title(fig, Ld - 0.02, Tb - 0.44, 'd', 'On the insurance label\nit does not lead')

    hs = [handle('o', BLUE, True, 'MedSigLIP'), handle('s', VERMILLION, True, 'RAD-DINO'), handle('D', INK, True, 'three encoders together'),
          handle('o', INK, True, 'filled: seeds 0 to 9'), handle('o', INK, False, 'open: seeds 10 to 19'), handle('o', INK, 'half', 'half filled: all 20 seeds')]
    top_legend(fig, hs, 0.04, 3, left=0.9, columnspacing=1.6)
    save(fig, 'fig_favourable', png)


def fig_favourable_seedsets(png):
    """Appendix: the twelve feature maps by encoder and seed set, with the result after the Holm correction."""
    m = _fv()
    La, R, rowh = 2.86, 0.10, 0.245
    Ta = 0.82
    ha_ = len(FMAPS) * rowh
    H = Ta + ha_ + 0.62
    fig = canvas(H)
    ax = axes_in(fig, La, Ta, WIDTH - La - R, ha_)
    r2 = [v for v, _ in FMAPS].index('bsp_r2')
    ax.axhspan(r2 - 0.5, r2 + 0.5, color='#FBF3E4', zorder=0)
    for i, (v, _) in enumerate(FMAPS):
        if i != r2 and i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color=STRIPE, zorder=0)
        for (e, s, filled), dy in zip(SERIES, (-0.30, -0.10, 0.10, 0.30)):
            r = m[(m['variant'] == v) & (m['model'] == e) & (m['seedset'] == s)]
            assert len(r) == 1, (v, e, s, len(r))
            r = r.iloc[0]
            assert r['n_seeds'] == 10
            h = T90_10 * r['delta_sd'] / np.sqrt(10)
            name = ENC[e]
            point(ax, r['delta_mean'], i + dy, r['delta_mean'] - h, r['delta_mean'] + h, ENC_COL[name], ENC_MRK[name], filled, ms=3.6)
            if r['favourable'] == 1 or r['unfavourable'] == 1:
                # the asterisk sits directly beside the interval of its own marker, on the same line
                right = r['favourable'] == 1
                xs_ = min(0.0475, r['delta_mean'] + h) if right else max(-0.0475, r['delta_mean'] - h)
                ax.plot([xs_ + (0.0019 if right else -0.0019)], [i + dy], marker=(6, 2, 0), color=ENC_COL[name], markersize=5.0, markeredgewidth=0.9,
                        linestyle='none', zorder=5, clip_on=False)
    zero(ax)
    ax.set_yticks(range(len(FMAPS)))
    ax.set_yticklabels([n for _, n in FMAPS], color=INK)
    ax.get_yticklabels()[r2].set_fontweight('bold')
    ax.set_ylim(len(FMAPS) - 0.5, -0.5)
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(-0.05, 0.05)
    ax.set_xlabel('Difference in test accuracy, quantum kernel SVM minus best classical model', labelpad=15, x=(WIDTH / 2 - La + 0.6) / (WIDTH - La - R))
    xcues(ax)
    grid(ax, 'x')
    panel_title(fig, 0.06, Ta - 0.24, '', 'Two and three repetitions lead the best classical model in all four cells (original analysis)')
    hs = [handle('o', BLUE, True, 'MedSigLIP'), handle('s', VERMILLION, True, 'RAD-DINO'),
          Line2D([], [], linestyle='none', marker=(6, 2, 0), color=INK, markersize=5.5, markeredgewidth=0.9, label='ahead or behind after Holm'),
          handle('o', INK, True, 'filled: seeds 0 to 9'), handle('o', INK, False, 'open: seeds 10 to 19')]
    top_legend(fig, hs, 0.04, 3, left=0.9, columnspacing=1.6)
    save(fig, 'fig_favourable_seedsets', png)


# ---------------------------------------------------------------------------------------------
# Concentration against the number of qubits, with and without the bandwidth rule
# ---------------------------------------------------------------------------------------------
def qaxis(ax, labels=True):
    ax.set_xticks(range(len(QLAB)))
    ax.set_xticklabels(QTICK if labels else [], linespacing=1.0)
    ax.set_xlim(-0.5, len(QLAB) - 0.5)


def fig_concentration(png):
    s = rd('xs_summary.csv')
    s = s[s['prep'] == 'train_only'].copy()
    s['q_label'] = s['q_label'].astype(str)
    L, R, h = 0.95, 0.12, 1.55
    tops = [0.82, 0.82 + h + 0.46]
    H = tops[1] + h + 0.62
    fig = canvas(H)
    axes = [axes_in(fig, L, t, WIDTH - L - R, h) for t in tops]
    for ax, col, ylab in ((axes[0], 'offdiag_mean_unrounded_mean', 'Mean off-diagonal\nkernel entry'),
                          (axes[1], 'frac_below_1e-3_mean', 'Share of entries\nbelow 0.001')):
        for e in SCALE_ENC:
            name = ENC[e]
            for beta, ls, filled in (('1', '-', True), ('1/sqrt(q/16)', '--', False)):
                d = s[(s['model'] == e) & (s['beta_name'] == beta)].set_index('q_label').reindex(QLAB)
                assert d[col].notna().all(), (e, beta)
                assert (d['n_seeds'] == 10).all()
                y = d[col].values if col.startswith('frac') else np.maximum(d[col].values, FLOOR)
                ax.plot(range(len(QLAB)), y, linestyle=ls, color=ENC_COL[name], marker=ENC_MRK[name], linewidth=LW,
                        markerfacecolor=ENC_COL[name] if filled else 'white', markeredgewidth=0.9, markersize=4.4)
        ax.set_ylabel(ylab)
        grid(ax)
    qaxis(axes[0], False)
    qaxis(axes[1])
    axes[1].set_xlabel('Number of qubits', labelpad=1)
    axes[0].set_yscale('log')
    axes[0].set_ylim(FLOOR / 3, 3)
    axes[0].set_yticks([1e-12, 1e-9, 1e-6, 1e-3, 1])
    axes[0].set_yticklabels([r'$\leq 10^{-12}$', r'$10^{-9}$', r'$10^{-6}$', r'$10^{-3}$', '1'])
    axes[0].minorticks_off()
    axes[0].axhline(1e-3, color=MUTED, linewidth=0.7, linestyle=':')
    axes[1].text(-0.4, 0.52, 'half', color=MUTED, fontsize=FS_NOTE, va='bottom', ha='left')
    axes[1].set_ylim(-0.03, 1.03)
    axes[1].axhline(0.5, color=MUTED, linewidth=0.7, linestyle=':')
    panel_title(fig, 0.06, tops[0] - 0.24, 'a', 'Without the rule the mean kernel entry collapses as qubits are added; with it, it does not')
    panel_title(fig, 0.06, tops[1] - 0.24, 'b', 'Without the rule most entries fall below 0.001 from 48 to 96 qubits on; with it, almost none')
    hs = [handle(ENC_MRK[ENC[e]], ENC_COL[ENC[e]], True, ENC[e], '-') for e in SCALE_ENC]
    hs += [Line2D([], [], color=INK, linestyle='-', marker='o', markersize=4.4, label=r'without the rule ($\beta=1$)'),
           Line2D([], [], color=INK, linestyle='--', marker='o', markersize=4.4, markerfacecolor='white',
                  label=r'with the bandwidth rule ($\beta=1/\sqrt{q/16}$)')]
    top_legend(fig, hs[:3], 0.04, 3, handlelength=2.6)
    top_legend(fig, hs[3:], 0.22, 2, handlelength=2.6)
    save(fig, 'fig_concentration', png)


# ---------------------------------------------------------------------------------------------
# Quantum minus tuned RBF against the number of qubits, F1 and AUC
# ---------------------------------------------------------------------------------------------
def fig_scale_gap(png):
    t = rd('xs_paired_tests.csv')
    t = t[(t['contrast'] == 'C2_primary_Qcv_rule_minus_RBFcv') & (t['prep'] == 'train_only')].copy()
    t['q_label'] = t['q_label'].astype(str)
    L, R, h = 0.78, 0.12, 1.66
    tops = [0.60, 0.60 + h + 0.44]
    H = tops[1] + h + 0.62
    fig = canvas(H)
    axes = [axes_in(fig, L, tp, WIDTH - L - R, h) for tp in tops]
    dodge = {SCALE_ENC[0]: -0.24, SCALE_ENC[1]: 0.0, SCALE_ENC[2]: 0.24}
    lims = {'f1': (-0.078, 0.052), 'auc': (-0.078, 0.052)}
    for ax, metric, ylab in ((axes[0], 'f1', 'Difference in test F1'), (axes[1], 'auc', 'Difference in test AUC')):
        lo_, hi_ = lims[metric]
        ax.axhspan(-0.03, 0.03, color=BAND, zorder=0)
        zero(ax, False)
        for e in SCALE_ENC:
            name = ENC[e]
            d = t[(t['model'] == e) & (t['metric'] == metric)].set_index('q_label').reindex(QLAB)
            assert d['mean_diff'].notna().all() and (d['n_seeds'] == 10).all(), (e, metric)
            for i, (_, r) in enumerate(d.iterrows()):
                x = i + dodge[e]
                col = ENC_COL[name]
                if r['mean_diff'] < lo_:
                    # a mean below the axis range: drawn at the lower edge as a mark that points down, with its value beside it
                    ax.plot([x, x], [lo_ + 0.003, min(r['ci90_hi'], hi_)], color=col, linewidth=1.2, zorder=3, solid_capstyle='butt')
                    ax.plot([x], [lo_ + 0.006], marker='v', color=col, markersize=6.2, linestyle='none', markerfacecolor='white', markeredgewidth=1.1, zorder=4)
                    side = -1 if dodge[e] <= 0 else 1
                    ax.text(x + side * 0.20, lo_ + 0.004, '\N{MINUS SIGN}%.3f' % abs(r['mean_diff']), ha='right' if side < 0 else 'left', va='bottom', fontsize=FS_NOTE, color=col)
                    continue
                settled = r['verdict'] != 'NOT SHOWN'
                lower = r['verdict'] == 'QUANTUM LOWER'
                ax.plot([x, x], [max(r['ci90_lo'], lo_), min(r['ci90_hi'], hi_)], color=col, linewidth=1.2, zorder=3, solid_capstyle='butt')
                ax.plot([x], [r['mean_diff']], marker=ENC_MRK[name], color=INK if lower else col, markersize=5.6 if lower else 4.6, linestyle='none', zorder=4,
                        markerfacecolor=col if settled else 'white', markeredgewidth=1.5 if lower else 0.9)
        ax.set_ylabel(ylab)
        ax.set_ylim(lo_, hi_)
        ax.set_yticks([-0.06, -0.03, 0, 0.03])
        ax.set_yticklabels(['\N{MINUS SIGN}0.06', '\N{MINUS SIGN}0.03', '0', '0.03'])
        grid(ax)
        for i in range(len(QLAB) - 1):
            ax.axvline(i + 0.5, color=GRID, linewidth=0.4, zorder=0)
        ax.text(len(QLAB) - 0.56, 0.0312, 'margin \N{PLUS-MINUS SIGN}0.03', color=MUTED, fontsize=FS_NOTE, va='bottom', ha='right')
        ax.text(-0.44, 0.0508, '\N{UPWARDS ARROW} ' + Q_AHEAD, color=MUTED, fontsize=FS_NOTE, va='top', ha='left')
        ax.text(-0.44, -0.0765, '\N{DOWNWARDS ARROW} tuned RBF SVM ahead', color=MUTED, fontsize=FS_NOTE, va='bottom', ha='left')
    qaxis(axes[0], False)
    qaxis(axes[1])
    axes[1].set_xlabel('Number of qubits', labelpad=1)
    n_in = {m_: int(((t['metric'] == m_) & (t['verdict'] == 'PARITY')).sum()) for m_ in ('f1', 'auc')}
    n_up = {m_: int(((t['metric'] == m_) & (t['verdict'] == 'QUANTUM HIGHER')).sum()) for m_ in ('f1', 'auc')}
    assert len(t) == 66 and n_up == {'f1': 0, 'auc': 0}, n_up
    panel_title(fig, 0.06, tops[0] - 0.24, 'a', 'By F1 the quantum kernel SVM is inside the margin in %d of 33 cells and ahead in none' % n_in['f1'])
    panel_title(fig, 0.06, tops[1] - 0.24, 'b', 'By AUC it is inside the margin in %d of 33 cells and ahead in none' % n_in['auc'])
    e0, e1, e2 = (ENC[e] for e in SCALE_ENC)
    hs = [handle(ENC_MRK[e0], ENC_COL[e0], True, e0, ms=4.6), handle(ENC_MRK[e1], ENC_COL[e1], True, e1, ms=4.6), handle(ENC_MRK[e2], ENC_COL[e2], True, e2, ms=4.6),
          handle('o', MUTED, True, 'inside the margin', ms=4.6),
          Line2D([], [], marker='o', color=INK, linestyle='none', markersize=5.6, markerfacecolor=MUTED, markeredgewidth=1.5, label='lower'),
          handle('o', MUTED, False, 'inconclusive', ms=4.6)]
    top_legend(fig, hs, 0.04, 6, columnspacing=1.2, handletextpad=0.15)
    save(fig, 'fig_scale_gap', png)


# ---------------------------------------------------------------------------------------------
# Learning curves up to the full pool of 36,837 training rows
# ---------------------------------------------------------------------------------------------
def fig_learning_curves(png):
    g = rd('s5_gaps_large.csv')
    g = g[(g['label'] == 'ins') & (g['q'] == 16)].copy()
    assert g['N_train'].max() == 36837
    L, w, gap, R, top, h = 0.62, 2.36, 0.98, 0.12, 0.84, 1.75
    H = top + h + 0.50
    fig = canvas(H)
    ax = axes_in(fig, L, top, w, h)
    bx = axes_in(fig, L + w + gap, top, WIDTH - (L + w + gap) - R, h)
    bx.axhspan(-0.005, 0.005, color=BAND, zorder=0)
    zero(bx, False)
    for e, f in (('medsiglip', 1 / 1.035), ('rad-dino', 1.035)):
        name = ENC[e]
        d = g[g['encoder'] == e].sort_values('N_train')
        assert len(d) == 7, len(d)
        c, m = ENC_COL[name], ENC_MRK[name]
        ax.plot(d['N_train'], d['auc_quantum'], color=c, marker=m, linestyle='-', markersize=4.4, linewidth=LW)
        ax.plot(d['N_train'], d['auc_rbf'], color=c, marker=m, linestyle='--', markersize=4.4, markerfacecolor='white',
                markeredgewidth=0.9, linewidth=LW)
        for _, r in d.iterrows():
            point(bx, r['N_train'] * f, r['gap_auc'], r['ci90_low'], r['ci90_high'], c, m, True, horizontal=False, ms=4.4)
    # seven training sizes; the tick at 30,000 carries no label, because the full pool (36,837) is next to it
    ticks = [1000, 2000, 4000, 8000, 16000, 30000, 36837]
    for a in (ax, bx):
        a.set_xscale('log')
        a.set_xticks(ticks)
        a.set_xticklabels(['1,000', '2,000', '4,000', '8,000', '16,000', '', '36,837'], fontsize=FS_NOTE)
        a.minorticks_off()
        a.set_xlim(850, 46000)
        a.set_xlabel('Training rows')
        grid(a)
    ax.set_ylabel('Test AUC')
    bx.set_ylabel('Difference in test AUC')
    bx.set_ylim(-0.0068, 0.0068)
    bx.text(44000, 0.00515, 'margin \N{PLUS-MINUS SIGN}0.005', color=MUTED, fontsize=FS_NOTE, va='bottom', ha='right')
    bx.text(900, 0.0066, '\N{UPWARDS ARROW} ' + Q_AHEAD, color=MUTED, fontsize=FS_NOTE, va='top', ha='left')
    bx.text(900, -0.0066, '\N{DOWNWARDS ARROW} RBF ahead', color=MUTED, fontsize=FS_NOTE, va='bottom', ha='left')
    panel_title(fig, 0.06, top - 0.44, 'a', 'The two tuned kernels gain alike\nwith more training rows')
    panel_title(fig, L + w + gap - 0.62, top - 0.44, 'b', 'Their difference stays inside the\nmargin of 0.005 AUC')
    hs = [handle('o', BLUE, True, 'MedSigLIP'), handle('s', VERMILLION, True, 'RAD-DINO'),
          Line2D([], [], color=INK, linestyle='-', marker='o', markersize=4.4, label='quantum kernel SVM, tuned'),
          Line2D([], [], color=INK, linestyle='--', marker='o', markersize=4.4, markerfacecolor='white', label='RBF SVM, tuned')]
    top_legend(fig, hs, 0.04, 4, handlelength=2.4)
    save(fig, 'fig_learning_curves', png)


# ---------------------------------------------------------------------------------------------
# Finite shots: sampled kernel minus exact kernel
# ---------------------------------------------------------------------------------------------
def fig_finite_shot(png):
    c = rd('fs_contrasts.csv')
    c = c[(c['contrast'] == 'shots_minus_exact') & (c['mode'] == 'psd')].copy()
    c['beta_name'] = c['beta_name'].astype(str)
    cells = [(4, '1', '#9ECAE1', 'v', ':', '4 qubits'), (8, '1', '#6BAED6', 'D', (0, (1, 1)), '8 qubits'),
             (12, '1', '#3182BD', 'o', (0, (4, 1.5)), '12 qubits'), (16, '1', '#08519C', 'P', '-', '16 qubits'),
             (64, '1', VERMILLION, 's', '--', r'64 qubits, $\beta=1$'),
             (64, '1/sqrt(q/16)', GREEN, '^', '-.', '64 qubits, bandwidth rule')]
    shots = [64, 256, 1024, 4096, 16384]
    L, R, gap, h = 0.92, 0.12, 0.14, 1.55
    w = (WIDTH - L - R - gap) / 2
    tops = [1.02, 1.02 + h + 0.16]
    H = tops[1] + h + 0.48
    fig = canvas(H)
    axes = np.array([[axes_in(fig, L + j * (w + gap), t, w, h) for j in (0, 1)] for t in tops])
    for i, (metric, ylab, margin) in enumerate((('test_f1', 'F1 change', 0.02), ('test_auc', 'AUC change', 0.02))):
        for j, e in enumerate(('medsiglip-v2', 'rad-dino')):
            ax = axes[i, j]
            ax.text(0.015, 0.97, 'abcd'[2 * i + j], transform=ax.transAxes, fontweight='bold', fontsize=FS_TITLE, va='top', ha='left', color=INK, zorder=6)
            ax.axhspan(-margin, margin, color=BAND, zorder=0)
            zero(ax, False)
            ax.axvline(4096, color=INK, linewidth=0.9, linestyle=':', zorder=1)
            for k, (q, beta, col, mk, ls, lab) in enumerate(cells):
                d = c[(c['model'] == e) & (c['q'] == q) & (c['beta_name'] == beta) & (c['metric'] == metric)]
                d = d.set_index('shots').reindex(shots)
                assert d['delta_mean'].notna().all() and (d['n_seeds'] == 10).all(), (e, q, beta, metric)
                xs_ = np.array(shots) * (1.12 ** (k - 2.5))
                ax.plot(xs_, d['delta_mean'].values, color=col, linestyle=ls, linewidth=LW, zorder=2)
                for x, (_, r) in zip(xs_, d.iterrows()):
                    point(ax, x, r['delta_mean'], r['t90_low'], r['t90_high'], col, mk, True, horizontal=False, ms=3.9)
            ax.set_xscale('log', base=2)
            ax.set_xticks(shots)
            ax.set_xticklabels(['64', '256', '1,024', '4,096', '16,384'] if i == 1 else [])
            ax.minorticks_off()
            grid(ax)
            if i == 0:
                ax.set_title(ENC[e] + (' (test F1)' if metric == 'test_f1' else ''))
            if i == 1:
                ax.set_xlabel('Shots per kernel entry')
            if j == 0:
                ax.set_ylabel(ylab)
        lo = min(axes[i, 0].get_ylim()[0], axes[i, 1].get_ylim()[0])
        hi = max(axes[i, 0].get_ylim()[1], axes[i, 1].get_ylim()[1])
        for j in (0, 1):
            axes[i, j].set_ylim(lo, hi)
        axes[i, 1].set_yticklabels([])
        axes[i, 1].tick_params(axis='y', length=0)
        axes[i, 1].text(16384 * 1.25, -margin - 0.003, 'margin \N{PLUS-MINUS SIGN}0.02', color=MUTED, fontsize=FS_NOTE, va='top', ha='right')
        axes[i, 1].text(16384 * 1.25, lo + 0.03 * (hi - lo), '\N{DOWNWARDS ARROW} sampling lowers the score', color=MUTED, fontsize=FS_NOTE, va='bottom', ha='right',
                        bbox=dict(facecolor='white', edgecolor='none', pad=1.2), zorder=5)
    axes[0, 0].text(4096 / 1.14, axes[0, 0].get_ylim()[0] + 0.20 * (axes[0, 0].get_ylim()[1] - axes[0, 0].get_ylim()[0]), '4,096 shots', color=INK, fontsize=FS_NOTE, va='bottom', ha='right')
    panel_title(fig, 0.06, 0.05, '', 'With 4,096 shots per kernel entry the mean score of the sampled kernel stays inside the margin\nof the exact kernel in every cell')
    hs = [Line2D([], [], color=col, linestyle=ls, marker=mk, markersize=3.9, linewidth=LW, label=lab) for _, _, col, mk, ls, lab in cells]
    top_legend(fig, hs, 0.46, 3, handlelength=2.4, columnspacing=1.6)
    save(fig, 'fig_finite_shot', png)


# ---------------------------------------------------------------------------------------------
# Provenance table of the supplementary document
# ---------------------------------------------------------------------------------------------
FIG_DATA = {'overview': ['xh_family.csv', 'xo_family.csv', 's5_primary.csv', 'mlp_per_seed.csv', 'mlp_contrasts.csv', 'fv_map_level.csv',
                         'wg_map_level.csv', 'wg_decision.json', 'cmp_contrasts.csv', 'xs_summary.csv'],
            'bands': ['a_cell_means.csv', 'xh_family.csv', 'xo_family.csv', 'ba_family.csv'],
            'concentration': ['xs_summary.csv'],
            'scale_gap': ['xs_paired_tests.csv'],
            'learning_curves': ['s5_gaps_large.csv'],
            'finite_shot': ['fs_contrasts.csv'],
            'favourable': ['fv_map_level.csv', 'wg_map_level.csv', 'wg_decision.json', 'cmp_contrasts.csv', 'mlp_contrasts.csv', 'mlp_per_seed.csv',
                           'b2e_family_level.csv'],
            'favourable_seedsets': ['fv_map_level.csv']}
# Plain-word description of every result folder, printed beside the folder name in the provenance table
# (several folder names carry internal run codes).
ALIAS = {
    '2026-11_audit/G_embeddings_provenance': 'provenance audit of the original embeddings',
    '2026-11_bands_auc': 'bands read by AUC next to F1',
    '2026-11_bands_holdout': 'bands on seeds 10 to 19',
    '2026-11_bands_holdout/rerun_v2_holdout': 'per-fit results of the bands, seeds 10 to 19',
    '2026-11_bands_holm': 'bands with multiplicity control, seeds 0 to 9',
    '2026-11_bands_holm/refit_rerun_v2': 'per-fit results of the band refit, seeds 0 to 9',
    '2026-11_bands_pool': 'bands on the pool with a fixed test set',
    '2026-11_bands_tuned_quantum': 'bands with a tuned quantum arm',
    '2026-11_bands_tuned_quantum_widegrid': 'bands with a tuned quantum arm, wider grids for both arms',
    '2026-11_bands_holm/clean_export_2026-11-14': 'band tables refitted from a clean export of the code',
    '2026-11_effrank_v2': 'effective rank of the kernels',
    '2026-11_extract': 'encoder screen on re-extracted embeddings',
    '2026-11_featuremap_screen_v2': 'screen of twelve feature maps',
    '2026-11_favourable_regime': 'engineered labels and first census of saved contrasts',
    '2026-11_favourable_regime_widegrid': 'engineered labels with widened grids',
    '2026-11_finite_shot': 'finite-shot sweep',
    '2026-11_kernel_geometry_v2': 'geometric difference and model complexity',
    '2026-11_lead_census': 'census of the experiments up to 11 November 2026, in nested subsets',
    '2026-11_method_best_classical': 'best tuned classical model (Band C, first run)',
    '2026-11_method_chexpert_insurance': 'second chest radiograph set',
    '2026-11_method_data_matched_entanglement': 'entangling pattern chosen from the data',
    '2026-11_method_chexpert_labels': 'six finding labels',
    '2026-11_method_comorbidity_labels': 'three composite labels',
    '2026-11_method_encoding_range': 'eight angle encodings',
    '2026-11_method_equivalence': 'equivalence tests (first round)',
    '2026-11_method_equivalence/x4': 'equivalence tests, extended',
    '2026-11_method_geometry_guided': 'geometry-guided kernel selection',
    '2026-11_method_hybrid_kernels_pqk': 'hybrid kernel sets and projected kernels',
    '2026-11_method_interpretability': 'interpretability readings',
    '2026-11_method_interpretability/S9b': 'checks of the interpretability outcomes',
    '2026-11_method_larger_n': 'larger training sets, first run',
    '2026-11_method_larger_n/S5': 'learning curves up to the full pool',
    '2026-11_method_larger_n/S6': 'choice of training rows (coreset rerun)',
    '2026-11_method_larger_n/S6b_medsiglip': 'choice of training rows, selection on a second encoder',
    '2026-11_method_larger_n/S6c_shuffled_tuning': 'choice of training rows, rerun with random tuning rows',
    '2026-11_method_larger_n/S7': 'full embedding and second cohort, first round',
    '2026-11_method_larger_n/S9': 'full embedding, independent draws and second cohort, second round',
    '2026-11_method_larger_n/S9_rerun': 'recomputation of the second round',
    '2026-11_method_mnist_fmnist': 'MNIST and Fashion-MNIST',
    '2026-11_method_mpi_scaling': 'multi-GPU scaling and GPU types',
    '2026-11_multigpu_h200_same_node': 'multi-GPU scaling on four H200 GPUs of one node',
    '2026-11_multigpu_l40s_same_node': 'multi-GPU scaling on four L40S GPUs of one node',
    '2026-11_method_pooled_edge': 'pooled test of one encoder against the linear SVM',
    '2026-11_method_q2sar_replication': 'published hybrid-kernel pipeline on molecule data',
    '2026-11_method_reopen_dead_ends': 'reopened circuit variants',
    '2026-11_method_stacking_diversity': 'stacking',
    '2026-11_method_subgroup_behaviour': 'subgroup behaviour',
    '2026-11_method_trained_kernel': 'alignment-trained kernel',
    '2026-11_method_uci_datasets': 'ten public tabular datasets',
    '2026-11_noise_v2': 'noise-model pilot',
    '2026-11_noise_v3': 'noise model with ten seeds and three noise levels',
    '2026-11_pooling': 'pooled differences',
    '2026-11_pos_p1_reservoir': 'screen of a quantum reservoir on echocardiography sequences',
    '2026-11_pos_p2_covariant': 'screen of a permutation-covariant kernel on clip sets',
    '2026-11_pos_p3_residual': 'screen of re-uploading circuits on matched cohorts',
    '2026-11_pos_p4_bottleneck': 'screen of a learned projection with a quantum kernel',
    '2026-11_pos_p5_density': 'screen of density-matrix classifiers',
    '2026-11_pos_p6_noise_model': 'noise from a device calibration table, 12 to 20 qubits',
    '2026-11_pos_p6_noise_model/sensitivity_widegrid': 'noise from a device calibration table, wider quantum grids',
    '2026-11_favourable_regime_widegrid2': 'engineered labels, second widening for one feature map',
    '2026-11_favourable_regime_comparators': 'engineered labels, comparators without an iterative solver and retuned non-kernel models',
    '2026-11_favourable_regime_comparators_mlp': 'engineered labels, perceptron on a grid widened in stages',
    '2026-11_bands_two_repetition': 'bands with the two-repetition feature map on the insurance label',
    '2026-11_rerun_v2': 'corrected grid of the bands, first run',
    '2026-11_round8_followups/F1': 'age link with further controls',
    '2026-11_round8_followups/F2': 'numerical precision of the fits',
    '2026-11_round8_followups/F3': 'check of the faster solver of the coreset selection',
    '2026-11_round8_followups/F3b_solver_medsiglip': 'check of the faster solver on the second selection encoder',
    '2026-11_round8_followups/F3c_gpu_gradients': 'diagnostic of the solver difference: gradients saved in a rerun on GPU, both solvers run on CPU',
    '2026-11_round8_followups/F4': 'second cohort on extended grids, third round',
    '2026-11_round8_followups/F4b_partition_bandwidth': 'second cohort, other inner partition and two lower bandwidth points',
    '2026-11_round8_followups/F5': 'patient overlap of the pool',
    '2026-11_scale_gpu/crosscheck_mps': 'cross-check of the tensor-network simulator',
    '2026-11_scale_v2': 'scale experiment, three seeds (superseded)',
    '2026-11_scale_v3': 'scale experiment, ten seeds',
    '2026-11_tier3_labels': 'five further labels, five seeds (superseded)',
    '2026-11_tier3_labels_v2': 'five further labels, ten seeds',
    '2026-11_proposition_check': 'numerical check of the small-angle form of the kernel',
    '2026-11_trained_circuit_t07c': 'trainable circuit, calibrated schedule',
    '2026-11_trained_circuit_t07d': 'trainable circuit, wider grid and longer training',
    '2026-11_scale_v3_seeds10to19': 'scale experiment on seeds 10 to 19 and with 20 seeds pooled',
    '2026-11_scale_v3_widegrid': 'scale experiment with widened tuning grids',
    '2026-11_scale_v3_cpu_check': 'scale experiment recomputed on three processor families',
    '2026-11_issues_55_56_57_exact': 'exact rerun of three follow-up experiments; supervised projection with untuned kernels',
    '2026-11_finite_shot_large_q': 'finite-shot sweep above 64 qubits',
    '2026-11_noise_v3_all_rows': 'noise model at 8 qubits on every training row',
    '2026-11_echo_new_splits': 'second cohort on ten new patient-level splits',
    '2026-11_favourable_regime_svm_converged': 'engineered labels, kernel SVMs fitted with no iteration cap and all controls combined',
    '2026-11_favourable_regime_comparators_mlp_ext': 'engineered labels, cost of a fourth stage of the perceptron ladder',
    '2026-11_favourable_regime_comparators_mlp_stage4_subset': 'engineered labels, fourth perceptron stage on a fifth of the units',
    '2026-11_favourable_regime_fresh_patients': 'engineered labels on patients outside the original subsets',
    '2026-11_favourable_regime_large_q': 'engineered labels at 20 to 32 qubits',
    '2026-11_lead_census_all_runs': 'census of saved contrasts over every result folder',
    '2026-11_candidate_leads_new_data': 'the 16 census cells ahead of their strongest comparator, refitted on new patients',
    '2026-11_hybrid_selection_picks': 'which kernel the selecting and weighting arms used, from the original per-seed files',
    '2026-11_two_repetition_finding_labels': 'two-repetition map on six finding labels, first run',
    '2026-11_two_repetition_finding_labels_widegrid': 'two-repetition map on six finding labels, wide grids on both arms',
    '2026-11_bands_two_repetition_widegrid': 'bands with the two-repetition map, wide grids and scaling fitted on the training rows',
    '2026-11_bands_two_repetition_edges': 'bands with the two-repetition map, quantum grid extended to smaller bandwidths',
    '2026-11_minmax_audit/paper_data_to': 'train-only aggregate tables and contrasts assembled for the paper',
    '2026-11_public_b01_train_only': 'non-medical benchmarks on DYRK1A and Fashion-MNIST (train-only rescaling)',
    '2026-11_kernel_geometry_effrank_train_only': 'kernel geometry and effective rank (train-only rescaling)',
    '2026-11_method_hybrid_mkl_ard_train_only': 'hybrid multiple-kernel learning and ARD bandwidths (train-only rescaling)',
    '2026-11_proposition_classifier': 'Proposition 1 tested at the level of the classifier',
    '2026-11_favourable_regime_train_only': 'engineered labels, train-only rescaling',
}


def alias_of(folder):
    if folder in ALIAS:
        return ALIAS[folder]
    if folder.endswith('_train_only') and folder[:-11] in ALIAS:
        return ALIAS[folder[:-11]] + ' (train-only rescaling)'
    parent = folder.rsplit('/', 1)[0]
    if parent in ALIAS:
        return ALIAS[parent]
    if parent.endswith('_train_only') and parent[:-11] in ALIAS:
        return ALIAS[parent[:-11]] + ' (train-only rescaling)'
    return ''


LINES_PER_PART = 54     # printed lines of one part of the provenance table, so that every part fits its page


def _row_lines(r):
    """Estimate of the printed lines of one row of the provenance table (four wrapped columns)."""
    import math
    import re
    folders = re.findall(r'\\path\{([^}]+)\}', r[1])
    fl_ = sum(len(x) + 2 for x in folders) + (26 if 'summary computed by hand' in r[1] else 0)
    commits = len(re.findall(r'\\texttt', r[3]))
    return max(1, math.ceil(fl_ / 38.0), math.ceil(len(r[2]) / 37.0), commits)


def _parts(rows):
    """Split the rows into parts of at most LINES_PER_PART estimated lines."""
    parts, cur, n = [], [], 0
    for r in rows:
        k = _row_lines(r)
        if cur and n + k > LINES_PER_PART:
            parts.append(cur)
            cur, n = [], 0
        cur.append(r)
        n += k
    if cur:
        parts.append(cur)
    return parts or [[]]


def provenance(png=None):
    import csv
    import glob
    import re
    if not os.path.isdir(os.path.join(HERE, 'sections')):
        print('provenance table skipped: the manuscript source (sections/) is not here')
        return
    with open(os.path.join(DATA, 'MANIFEST.csv'), newline='') as f:
        man = {r['data_file']: r for r in csv.DictReader(f)}

    def table_files(name):
        """Data files named in the comment header that build_tables.py writes into each table file."""
        path = os.path.join(HERE, 'tables', name + '.tex')
        if not os.path.exists(path):
            return None
        out = []
        for line in open(path, encoding='utf-8'):
            if not line.startswith('%'):
                break
            m = re.match(r'% data: data/(\S+)', line)
            if m:
                out.append(m.group(1))
            m = re.match(r'% src: (results/\S+)', line)
            if m and m.group(1) in by_source:
                out.append(by_source[m.group(1)])
        return out

    by_source = {r['source']: d for d, r in man.items() if r['source']}
    siblings = {}       # table file -> the table files written by the same generator function
    with open(os.path.join(HERE, 'tables', 'build_status.csv'), newline='') as f:
        for r in csv.DictReader(f):
            names = [x[:-4] for x in r['detail'].split() if x.endswith('.tex')]
            for x in names:
                siblings[x] = names
    items = []          # (kind, name) in order of appearance
    for path in sorted(glob.glob(os.path.join(HERE, 'sections', '*.tex'))):
        if os.path.basename(path) == 'B_provenance_table.tex':
            continue
        for line in open(path, encoding='utf-8'):
            line = line.split('%')[0]
            for kind, name in re.findall(r'\\input\{(tables|figures)/((?:tab|fig)_[A-Za-z0-9_]+)\}', line):
                if (kind, name) not in items:
                    items.append((kind, name))
    rows, missing = [], []
    for kind, name in items:
        if kind == 'tables':
            files = table_files(name)
            if files == []:     # a second table of one generator function carries no header of its own
                files = [d for x in siblings.get(name, []) for d in (table_files(x) or [])]
        else:
            files = FIG_DATA.get(name[4:])
        if files is None:
            missing.append(name)
            continue
        folders, commits, hand = [], [], False
        for d in files:
            m = man.get(d)
            if m is None:
                missing.append(name + ':' + d)
                continue
            if not m['source']:     # a summary made by hand: the manifest note names the folder it came from
                hand = True
                for fo in re.findall(r'results/([A-Za-z0-9_\-]+)', m['note']):
                    if fo not in folders:
                        folders.append(fo)
                continue
            fo = os.path.dirname(m['source'])
            fo = fo[len('results/'):] if fo.startswith('results/') else fo
            if fo not in folders:
                folders.append(fo)
            c = m['source_commit'][:8]
            if c and c not in commits:
                commits.append(c)
        ref = ('Table~\\ref{tab:%s}' if kind == 'tables' else 'Figure~\\ref{fig:%s}') % name[4:]
        fcell = ', '.join('\\path{%s}' % x for x in folders)
        if hand:
            fcell += (' (' if fcell else '(') + 'summary computed by hand)'
        als = []
        for x in folders:
            a = alias_of(x)
            if a and a not in als:
                als.append(a)
        noalias = [x for x in folders if not alias_of(x)]
        if noalias:
            missing.append(name + ': no plain-word description for ' + ', '.join(noalias))
        rows.append((ref, fcell or 'no data file (legend only)', '; '.join(als) or 'n/a', ', '.join('\\texttt{%s}' % c for c in commits) or 'n/a'))
    # Last block: result folders whose aggregate files are used only for numbers stated in the text.
    listed = set()
    for r_ in rows:
        listed |= set(re.findall(r'\\path\{([^}]+)\}', r_[1]))
    textonly = {}
    for d, m in sorted(man.items()):
        if m['source'] and m['note'].startswith('text:'):
            fo = os.path.dirname(m['source'])
            fo = fo[len('results/'):] if fo.startswith('results/') else fo
            if fo not in listed:
                textonly.setdefault(fo, []).append(m['source_commit'][:8])
    for fo in sorted(textonly):
        if not alias_of(fo):
            missing.append('text only: no plain-word description for ' + fo)
        rows.append(('Text only', '\\path{%s}' % fo, alias_of(fo) or 'n/a', ', '.join('\\texttt{%s}' % c for c in sorted(set(textonly[fo])))))
    parts = _parts(rows)
    out = ['% Written by make_figures.py from the headers of the table files and data/MANIFEST.csv. Do not edit by hand.']
    for k, part in enumerate(parts):
        out += ['\\begin{table}[!htbp]', '\\centering\\scriptsize',     # 8 pt at the 12 pt class size
                '\\caption{Provenance of the tables and figures, part %d of %d: folders of the code repository (under \\texttt{results/}) '
                'that hold the aggregate files behind each item, what each folder holds in plain words, and the last commit that changed those files. Folder names are printed as they appear in the repository; some carry internal run codes, which the third column replaces by a description.}' % (k + 1, len(parts)),
                '\\label{tab:provenance%s}' % ('' if k == 0 else '_%d' % (k + 1)),
                '\\setlength{\\tabcolsep}{4pt}\\renewcommand{\\arraystretch}{1.05}',
                '\\begin{tabular}{@{}p{0.11\\textwidth}>{\\raggedright\\arraybackslash}p{0.37\\textwidth}>{\\raggedright\\arraybackslash}p{0.31\\textwidth}>{\\raggedright\\arraybackslash}p{0.13\\textwidth}@{}}',
                '\\toprule', '\\textbf{Item} & \\textbf{Result folders} & \\textbf{Content} & \\textbf{Commits} \\\\', '\\midrule']
        out += ['%s & %s & %s & %s \\\\' % r for r in part]
        out += ['\\bottomrule', '\\end{tabular}', '\\end{table}', '']
    with open(os.path.join(HERE, 'sections', 'B_provenance_table.tex'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(out))
    print('wrote sections/B_provenance_table.tex: %d items in %d parts (%d folders used for text only)' % (len(rows), len(parts), len(textonly)))
    for m in missing:
        print('WARNING: no source recorded for', m)


FIGS = {'provenance': provenance, 'overview': fig_overview, 'bands': fig_bands, 'favourable': fig_favourable, 'favourable_seedsets': fig_favourable_seedsets,
        'concentration': fig_concentration, 'scale_gap': fig_scale_gap, 'learning_curves': fig_learning_curves,
        'finite_shot': fig_finite_shot}
# Candidate figures: drawn only when named with --only, written beside the figures of the paper and input by no section.
CANDIDATES = {}    # the candidate for Figure 3 (panel d from the final run) became the figure on 24 Nov 2026


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--png', default='', help='folder for PNG previews (not tracked)')
    ap.add_argument('--only', default='', help='comma-separated subset of: ' + ', '.join(FIGS) + '; candidates, drawn only when named: ' + ', '.join(CANDIDATES))
    a = ap.parse_args()
    for k in ([x for x in a.only.split(',') if x] or list(FIGS)):
        (FIGS.get(k) or CANDIDATES[k])(a.png)
    if PROBLEMS:
        print('LAYOUT PROBLEMS: %d' % len(PROBLEMS))
        for p in PROBLEMS:
            print('  ' + p)
        sys.exit(1)
    print('layout check: no text leaves the canvas and no two texts overlap')


if __name__ == '__main__':
    main()
