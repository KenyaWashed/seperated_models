"""Cross-expert linear readability: how well can expert j's hidden states (per layer) be predicted linearly from
expert i's, on the same inputs? Ridge R^2 averaged over ordered pairs i != j. Higher = experts 'speak' in mutually
readable features. Usage: python3 analysis/readability.py results/<run> [...]"""
import sys, json, torch, itertools
sys.path.insert(0, ".")
from e2d.model import GPT
from e2d.data import Data
torch.manual_seed(0)
D = Data(d="data", seq=128, seed=123); x, _ = D.batch(64, split="val")

def states(m):
    hs = []; h = m.emb(x) + m.pos[: x.shape[1]]
    for b in m.blocks: h = b(h); hs.append(h.reshape(-1, h.shape[-1]))
    return hs

def r2(A, B, lam=1e-2):
    A = A - A.mean(0); B = B - B.mean(0)
    W = torch.linalg.solve(A.T @ A + lam * len(A) * torch.eye(A.shape[1]), A.T @ B)
    return float(1 - ((A @ W - B) ** 2).sum() / (B ** 2).sum())

out = {}
for run in sys.argv[1:]:
    cfg = json.load(open(f"{run}/res.json")).get("args", {}) if False else None
    ms = []
    for k in range(8):
        try: sd = torch.load(f"{run}/small{k}.pt")
        except FileNotFoundError: break
        d = sd["emb.weight"].shape[1]; L = sum(1 for n in sd if n.endswith("fc.weight")); h = 1 if d <= 32 else 2
        m = GPT(d=d, L=L, h=h, T=sd["pos"].shape[0]); m.load_state_dict(sd); m.eval(); ms.append(m)
    with torch.no_grad(): S = [states(m) for m in ms]
    per_layer = []
    for l in range(len(S[0])):
        per_layer.append(sum(r2(S[i][l], S[j][l]) for i, j in itertools.permutations(range(len(ms)), 2)) / (len(ms) * (len(ms) - 1)))
    out[run] = [round(v, 3) for v in per_layer]; print(run, "R2 per layer", out[run], "mean %.3f" % (sum(per_layer) / len(per_layer)))
