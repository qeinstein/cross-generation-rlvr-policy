# My own check of the step 2 data: what does the target say at the first words of an answer?
import io, sys, tarfile, numpy as np
D = "/home/fluxx/.cache/rlvr_tmp/out_s2/out/data/"
for h in sys.argv[1:]:
    f = {}
    with tarfile.open(D + f"d_{h}.tgz") as t:
        for m in t:
            k = m.name.split("/")[-1][:-4]
            if m.name.endswith(".npy") and k in ("off", "shift", "host", "top", "ids", "idoff", "plen", "tbase", "trl"): f[k] = np.load(io.BytesIO(t.extractfile(m).read()), allow_pickle=False)
    print("==", h, {k: (v.shape, str(v.dtype)) for k, v in f.items()})
    off = f["off"]; st = off[:-1]; n = np.diff(off); s = f["shift"].astype(np.float32) / 256
    for k in range(4):
        i = st[n > k] + k; x = s[i]
        print(f"  word {k}: all 32 down by 2+ {100*np.mean((x <= -2).all(1)):5.1f}%  best shift among the 32 (median) {np.median(x.max(1)):+.2f}  top word's shift (median) {np.median(x[:,0]):+.2f}  at the floor -3: {100*np.mean((x<=-2.99).all(1)):.1f}%")
    print(f"  all places: all 32 down by 2+ {100*np.mean((s <= -2).all(1)):.2f}%, answers {len(st)}, places {len(s)}")
    P = f["plen"]; I = f["ids"]; o = f["idoff"]
    from collections import Counter
    print("  first token ids written:", Counter(int(I[o[a] + P[a]]) for a in range(len(P))).most_common(4))
