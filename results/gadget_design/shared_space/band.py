# Independent recheck: do two families' word states line up after a rotation, by size of direction? Own code, all 12 pairs, shuffled control. SVDs in the 768-word space.
import torch, itertools, sys
torch.set_num_threads(2)
D = "/home/fluxx/.cache/rlvr_tmp/out_s2/out/data/"; u = int(sys.argv[1])
tr = torch.arange(1024).view(16, 64)[torch.tensor([0, 2, 3, 5, 6, 8, 9, 11, 12, 13, 14, 15])].flatten(); te = torch.arange(1024).view(16, 64)[torch.tensor([1, 4, 7, 10])].flatten()
S = {}
for h in ("qwen", "smol", "olmo", "stable"):
    s = torch.load(D + f"scan_d_{h}.pt", mmap=True, map_location="cpu", weights_only=False); L = len(s["mean"])
    x = s["EB"][int((u + .5) / 12 * L)].double().clone(); del s
    x = x - x[tr].mean(0); e, U = torch.linalg.eigh(x[tr] @ x[tr].T); U = U.flip(1)[:, :766]; e = e.flip(0)[:766].clamp_min(1e-12).sqrt()
    V = x[tr].T @ U / e; S[h] = dict(U=U, s=e, Y=x[te] @ V)          # held-out words in the family's own directions, largest first
bands = [(0, 32), (32, 128), (128, 384), (384, 766)]; out = {True: [], False: []}
for p, q in itertools.permutations(S, 2):
    P, Q = S[p], S[q]
    for real in (True, False):
        Up = P["U"] if real else P["U"][torch.randperm(768, generator=torch.Generator().manual_seed(0))]
        a, _, b = torch.linalg.svd(P["s"][:, None] * (Up.T @ Q["U"]) * Q["s"]); z, y = P["Y"] @ a @ b, Q["Y"]
        out[real].append([float((y[:, i:j] * z[:, i:j]).sum() / y[:, i:j].norm() / z[:, i:j].norm()) for i, j in bands])
for real in (True, False):
    t = torch.tensor(out[real]); print("depth", u, "matched words " if real else "shuffled words", "mean", [round(float(v), 2) for v in t.mean(0)], "lowest pair", [round(float(v), 2) for v in t.min(0)[0]], flush=True)
