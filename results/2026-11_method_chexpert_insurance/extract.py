#!/usr/bin/env python
"""R4: embeddings of the CheXpert ExcludeSD test tfrecord (615 images) for four encoders, recipes pinned as in
experiments/H_reextract_embeddings, J_reextract_medsiglip_1to19, K_extract_extra_encoders. ORCD only.
Output: <OUT>/<encoder>.npz with E (n, d) float64, plus meta.npz (label y, patient index, row order; no raw ids) and
provenance.json. Prints counts and norms only.
"""
import io, os, sys, json, time, argparse
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tfrec

P = '/orcd/pool/006/lceli_shared/data/ChestXray/Resplit_ExcludeSD_CheXpert_test_insurance.tfrecord'
OUT = os.path.expanduser('~/orcd/pool/005/sebasmos/r4_chexpert/embeddings')
ENC = {
    'medsiglip': dict(ckpt='google/medsiglip-448', rev='9cea28a1a1195f665105faa6e8544c112fd960a4'),
    'rad-dino': dict(ckpt='microsoft/rad-dino', rev='110cbc18d5133582e320b43d53bf5c44e410c936'),
    'xraysiglip': dict(ckpt='StanfordAIMI/XraySigLIP__vit-b-16-siglip-512__webli', rev='e2ad64eee3c2a2ec746f4c0934b018c718917714'),
    'vit-b32-timm': dict(ckpt='timm/vit_base_patch32_224.augreg_in21k_ft_in1k', rev=None),
}
ap = argparse.ArgumentParser(); ap.add_argument('--batch', type=int, default=32); ap.add_argument('--encoders', default=','.join(ENC))
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
if dev == 'cuda' and torch.cuda.get_device_capability(0)[0] >= 10:
    print('GPU sm_100+ unsupported by this torch build; CPU', flush=True); dev = 'cpu'
os.makedirs(OUT, exist_ok=True)

recs = tfrec.load_all(P)
first = lambda r, k: r[k][0]
ins = np.array([first(r, 'insurance_type').decode() for r in recs])
y = (ins == 'Private Insurance').astype(int)
assert set(ins) == {'Private Insurance', 'Medicare', 'Medicaid'}
pats = [first(r, 'patient') for r in recs]
uniq = {p: i for i, p in enumerate(dict.fromkeys(pats))}
pid = np.array([uniq[p] for p in pats])                      # anonymous 0..n_patients-1 index, ORCD only
np.savez(f'{OUT}/meta.npz', y=y, patient=pid, ins=ins, sex=np.array([first(r, 'sex').decode() for r in recs]),
         age=np.array([first(r, 'age') for r in recs], float))
ims = [Image.open(io.BytesIO(first(r, 'jpg_bytes'))).convert('RGB') for r in recs]
print(f'records {len(ims)} positives {int(y.sum())} patients {len(uniq)} device={dev} torch={torch.__version__}', flush=True)
from huggingface_hub import snapshot_download


def run(name):
    spec = ENC[name]; t0 = time.time(); chunks = []
    if name == 'vit-b32-timm':
        import timm
        m = timm.create_model('vit_base_patch32_224.augreg_in21k_ft_in1k', pretrained=True, num_classes=0).eval().to(dev)
        tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=m))
        rev = os.path.basename(snapshot_download(spec['ckpt'], local_files_only=True))
        def fwd(b):
            x = torch.stack([tf(i) for i in b]).to(dev); return m.forward_features(x)[:, 0]
    else:
        from transformers import AutoImageProcessor, AutoModel, SiglipImageProcessor, SiglipVisionModel
        if name == 'rad-dino':
            proc = AutoImageProcessor.from_pretrained(spec['ckpt']); model = AutoModel.from_pretrained(spec['ckpt'], dtype=torch.float32).to(dev).eval()
        else:
            proc = SiglipImageProcessor.from_pretrained(spec['ckpt']); model = SiglipVisionModel.from_pretrained(spec['ckpt'], dtype=torch.float32).to(dev).eval()
        rev = os.path.basename(snapshot_download(spec['ckpt'], local_files_only=True))
        def fwd(b):
            px = proc(images=b, return_tensors='pt')['pixel_values'].to(dev)
            return model(pixel_values=px).pooler_output
    if spec['rev']:
        assert rev == spec['rev'], (rev, spec['rev'])
    with torch.no_grad():
        for s in range(0, len(ims), a.batch):
            chunks.append(fwd(ims[s:s + a.batch]).float().cpu().numpy())
    E = np.concatenate(chunks, 0).astype(np.float64)
    assert np.isfinite(E).all()
    nr = np.linalg.norm(E, axis=1)
    np.savez(f'{OUT}/{name}.npz', E=E)
    prov = dict(encoder=name, checkpoint=spec['ckpt'], revision=rev, dim=int(E.shape[1]), n=int(len(E)), norm_mean=float(nr.mean()),
                norm_sd=float(nr.std()), device=dev, torch=torch.__version__, job=os.environ.get('SLURM_JOB_ID', ''), host=os.uname().nodename,
                sec=round(time.time() - t0, 1), date=time.strftime('%Y-%m-%d %H:%M'))
    json.dump(prov, open(f'{OUT}/{name}_provenance.json', 'w'), indent=1)
    print(f'{name}: shape={E.shape} norm_mean={nr.mean():.4f} norm_sd={nr.std():.4f} rev={rev[:8]} {time.time() - t0:.0f}s', flush=True)
    del chunks


for n in a.encoders.split(','):
    try:
        run(n)
    except Exception as e:
        print(f'FAILED {n}: {type(e).__name__}: {str(e)[:300]}', flush=True)
