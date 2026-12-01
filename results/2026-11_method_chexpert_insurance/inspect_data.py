"""R4 step 1: aggregate inspection of the CheXpert ExcludeSD test tfrecord. Prints counts only."""
import collections, json, sys, io
import numpy as np
sys.path.insert(0, '.')
import tfrec
from PIL import Image

P = '/orcd/pool/006/lceli_shared/data/ChestXray/Resplit_ExcludeSD_CheXpert_test_insurance.tfrecord'
recs = tfrec.load_all(P)
print('records', len(recs))
keys = collections.Counter(k for r in recs for k in r)
print('keys', dict(keys))
def first(r, k):
    v = r.get(k); return v[0] if v else None
ins = collections.Counter(first(r, 'insurance_type').decode() for r in recs)
print('insurance_type', dict(ins))
pat = collections.Counter(first(r, 'patient') for r in recs)
print('n_patients', len(pat), 'images/patient dist', dict(collections.Counter(pat.values())))
# patient-level consistency of insurance
pi = collections.defaultdict(set)
for r in recs: pi[first(r, 'patient')].add(first(r, 'insurance_type').decode())
print('patients with >1 insurance value', sum(len(v) > 1 for v in pi.values()))
st = collections.Counter(first(r, 'study') for r in recs)
print('n_studies', len(st), 'dup image ids', len(recs) - len(set(first(r, 'image') for r in recs)), 'datasets', dict(collections.Counter(first(r,'dataset') for r in recs)))
for k in ('sex', 'race', 'view'):
    c = collections.Counter(first(r, k) for r in recs)
    print(k, {(x.decode() if isinstance(x, bytes) else x): n for x, n in c.items()})
ages = np.array([first(r, 'age') for r in recs], float)
print('age', 'mean %.1f sd %.1f min %.0f max %.0f' % (np.nanmean(ages), np.nanstd(ages), np.nanmin(ages), np.nanmax(ages)), 'nan', int(np.isnan(ages).sum()))
F = ['no_finding','enlarged_cardiomediastinum','cardiomegaly','airspace_opacity','lung_lesion','edema','consolidation','pneumonia','atelectasis','pneumothorax','pleural_effusion','pleural_other','fracture','support_devices']
for f in F:
    c = collections.Counter(first(r, f) for r in recs)
    print('finding', f, dict(sorted(c.items(), key=lambda t: str(t[0]))))
# images
sizes = collections.Counter(); modes = collections.Counter(); bad = 0
for r in recs:
    try:
        im = Image.open(io.BytesIO(first(r, 'jpg_bytes'))); sizes[im.size] += 1; modes[im.mode] += 1
    except Exception: bad += 1
print('image sizes', dict(sizes.most_common(5)), 'modes', dict(modes), 'undecodable', bad)
# insurance x sex / race for Private vs MM
for k in ('sex', 'race'):
    t = collections.Counter((first(r, 'insurance_type').decode(), (lambda x: x.decode() if isinstance(x, bytes) else x)(first(r, k))) for r in recs)
    print('ins x', k, dict(t))
