#!/usr/bin/env python
"""gen_tasks_r4.py -- writes tasks_r4.tsv (mode model q seeds), round-robin over the modes so every experiment progresses. Chunk = seeds per task so that a task takes about 25 minutes."""
ENC = ['medsiglip-448-v2', 'rad-dino']
BASE = {4: 60, 8: 107, 12: 175, 64: 155, 128: 203, 256: 320}
CELLS = {
    'l55': ([4, 8, 12, 64], 1.3), 'l56_pls': ([4, 8, 12, 64, 128], 1.1), 'l56_lda': ([4, 8, 12, 64, 128], 1.1),
    'l57': ([4, 8, 12], 0.0), 'k09': ([8, 12, 64, 256], 1.8), 'o08': ([4, 8, 12], 0.0), 't07': ([4, 8, 12], 0.0),
    'w27': ([4, 8, 12, 64, 128, 256], 1.6), 'scores': ([4, 8, 12, 64, 128, 256], 1.15),
    'd20_first': ([4, 8, 12, 64, 128, 256], 1.1), 'd20_last': ([4, 8, 12, 64, 128, 256], 1.1),
    'm22b': ([4, 8, 12, 64, 128, 256], 1.0), 'x03': ([8, 12, 64], 0.8),
}
FIX = {'l57': {4: 60, 8: 100, 12: 220}, 'o08': {4: 60, 8: 150, 12: 600}, 't07': {4: 150, 8: 250, 12: 400}}
lists = {}
for mode, (qs, f) in CELLS.items():
    L = []
    for q in qs:
        t = FIX[mode][q] if mode in FIX else BASE[q] * f
        ch = max(1, int(1500 // t))
        for m in ENC:
            for a in range(0, 20, ch):
                L.append((mode, m, q, f'{a}-{min(a + ch, 20) - 1}'))
    lists[mode] = L
# p23: one seed per task (heavy extended-precision Gram)
lists['p23'] = [('p23', m, q, f'{s}-{s}') for q in (128, 256) for m in ENC for s in range(5)]
order, i = [], 0
while any(lists.values()):
    for mode in list(lists):
        if lists[mode]:
            order.append(lists[mode].pop(0))
with open('tasks_r4.tsv', 'w') as f:
    for t in order:
        f.write('\t'.join(str(x) for x in t) + '\n')
print(len(order), 'tasks')
