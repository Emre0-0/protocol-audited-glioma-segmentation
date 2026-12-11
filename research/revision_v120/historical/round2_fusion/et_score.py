"""In-memory Dice/count subset of the vendored BraTS-GLI scorer, on 1-mm grids."""
import numpy as np
import cc3d
from scipy import ndimage as nd

S = nd.generate_binary_structure(3, 2)

def components(mask, label, pred):
    if not mask.any():
        return np.zeros(mask.shape, np.int32)
    d = nd.binary_dilation(mask, structure=S, iterations=3 if label == 3 else 5)
    cc = cc3d.connected_components(d, connectivity=26) * mask
    if pred:
        counts = np.bincount(cc.ravel())
        cc[counts[cc] <= (10 if label == 3 else 20)] = 0
    return cc

def grouped(a, pred):
    et = components(a == 3, 3, pred).astype(np.int32)
    if not et.any():
        return et
    for tissue in (1, 4):
        other = components(a == tissue, tissue, pred)
        if not other.any():
            continue
        pairs = sorted((int(i), int(j)) for i in np.unique(et) if i
                       for j in np.unique(other[nd.binary_dilation(et == i, structure=S)]) if j)
        if len(pairs) > 1:
            remap = np.arange(et.max()+1)
            groups = {j: et.max()+1+k for k,j in enumerate(dict.fromkeys(j for i,j in pairs))}
            for i,j in pairs:
                if remap[i] == i:
                    remap[i] = groups[j]
            et = remap[et]
    return et

def crop(a):
    support = (a==1)|(a==3)|(a==4)
    if not support.any():
        return (slice(0,1),)*3
    bounds = nd.find_objects(support, max_label=1)[0]
    return tuple(slice(max(0,b.start-6), min(n,b.stop+6)) for b,n in zip(bounds,a.shape))

def score(g, p):
    vol = np.count_nonzero(g)
    ps = np.bincount(p.ravel())
    used = set()
    tp = fn = 0
    total = 0.
    for i in np.unique(g):
        if not i:
            continue
        m = g==i
        ids = np.unique(p[nd.binary_dilation(m, structure=S, iterations=3)])
        ids = ids[ids!=0]
        used.update(ids)
        n = m.sum()
        if n > 10:
            tp += bool(len(ids))
            fn += not len(ids)
            if len(ids):
                total += 2*np.isin(p[m], ids).sum()/(n+ps[ids].sum())
    fp = len(set(np.unique(p))-{0}-used)
    return (vol, tp, fn, fp, total/(tp+fn+fp) if tp+fn+fp else 1.)

