"""Experiment 60a: export the existing Experiment-05 183-feature cache for four-class LOSO.
No features are recomputed. Adds (i) the fine activity code at each centre from the 50-Hz
timeline (y_orig), (ii) the four-class label, and (iii) block-safe flags: whether the window of
each context, and the 15-s window, lies entirely in valid annotated samples."""
import h5py, json, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[1]; OUT = R/"60_classical_four_class_loso/inputs"; OUT.mkdir(parents=True, exist_ok=True)
FS=50; CONTEXTS=[1,3,5,10,15]
# fine id -> four class: 0 SED, 1 LPA, 2 MVPA, 3 CARRIED ; falling(4) -> -1
FOUR = {0:3, 9:3, 14:3, 16:0, 5:0, 8:0, 10:0, 21:1, 7:1, 19:1, 20:1, 15:1,
        1:2, 2:2, 3:2, 6:2, 11:2, 12:2, 13:2, 17:2, 18:2, 22:2, 23:2, 4:-1}
tl = h5py.File(R/"02_timeline_50hz/toddler_continuous_50hz.h5","r")["W1"]
cache = h5py.File(R/"05_lightgbm_nested_context/feature_cache_183.h5","r")
names = json.loads(cache.attrs["feature_names_json"])
info = {}
for c in CONTEXTS:
    G = cache[f"context_{c}s"]; half = c*FS//2
    Xs=[];S=[];C=[];F=[];Y=[];B=[];B15=[];Y5=[]
    for sid in sorted(G.keys(), key=int):
        g=G[sid]; cen=g["center_sample"][:]; valid=tl[sid]["valid_mask"][:].astype(bool); yo=tl[sid]["y_orig"][:]
        cs=np.concatenate([[0],np.cumsum(~valid)])  # count of invalid samples
        def safe(h): return (cs[cen+h]-cs[cen-h])==0
        fine=yo[cen].astype(int); four=np.array([FOUR[int(v)] for v in fine])
        assert (four>=0).all(), sid
        Xs.append(g["X"][:].astype(np.float32)); S.append(np.full(len(cen),int(sid))); C.append(cen); F.append(fine); Y.append(four)
        B.append(safe(half)); B15.append(safe(15*FS//2)); Y5.append(g["y_behavior"][:])
    X=np.concatenate(Xs); np.savez(OUT/f"context_{c}s.npz", X=X, subject=np.concatenate(S), center=np.concatenate(C),
        fine=np.concatenate(F), y4=np.concatenate(Y), y5=np.concatenate(Y5), block_safe=np.concatenate(B), block_safe_15s=np.concatenate(B15))
    info[c]={"rows":int(len(X)),"block_safe":int(np.concatenate(B).sum()),"block_safe_15s":int(np.concatenate(B15).sum()),"finite":bool(np.isfinite(X).all())}
    print(c, info[c], flush=True)
json.dump({"contexts":info,"feature_names":names,"four_class_order":["SED","LPA","MVPA","CARRIED"]}, open(OUT/"export_manifest.json","w"), indent=1)
