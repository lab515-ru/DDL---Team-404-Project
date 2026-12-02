import glob, json, os, re
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.stats import rankdata

P = os.environ["P"]
f = glob.glob(P + "/data/epfl_rlc/**/positions_55x45.json", recursive=True)[0]
d = os.path.dirname(f)
R, C = 45, 55                       # assumed: id = row*55 + col


def load(name):
    out = []
    for e in json.load(open(f"{d}/{name}.json")):
        fr = int(re.search(r"_(\d+)\.jpeg", e["views"][0]["imageFile"]).group(1))
        out.append((fr, e["numPosition"]))
    return out


pos, neg = load("positive"), load("negative")
pr = np.array([(c // C, c % C) for _, c in pos])
nr = np.array([(c // C, c % C) for _, c in neg])
print("positives rows", pr[:, 0].min(), "-", pr[:, 0].max(), "cols", pr[:, 1].min(), "-", pr[:, 1].max())
print("negatives rows", nr[:, 0].min(), "-", nr[:, 0].max(), "cols", nr[:, 1].min(), "-", nr[:, 1].max())
inside = ((nr[:, 0] >= pr[:, 0].min()) & (nr[:, 0] <= pr[:, 0].max()) &
          (nr[:, 1] >= pr[:, 1].min()) & (nr[:, 1] <= pr[:, 1].max()))
print("negatives inside the positives' bounding box:", int(inside.sum()), "of", len(nr),
      f"({inside.mean():.2f})")

M = np.full((R, C), " ")
for r, c in nr:
    M[r, c] = "."
for r, c in pr:
    M[r, c] = "o" if M[r, c] == "." else "#"
print("\nmap ('#' positives only, '.' negatives only, 'o' both):")
print("\n".join("".join(row) for row in M))

frames = sorted({fr for fr, _ in pos + neg})
cut = frames[len(frames) // 2]
H = np.zeros((R, C))
for fr, c in pos:
    if fr < cut:
        H[c // C, c % C] += 1
H = uniform_filter(H, 3) + 1e-6 * np.random.RandomState(0).rand(R, C)
tp = [H[c // C, c % C] for fr, c in pos if fr >= cut]
tn = [(H[c // C, c % C], inside[i]) for i, (fr, c) in enumerate(neg) if fr >= cut]


def auc(p, n):
    r = rankdata(np.concatenate([p, n]))
    return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


print("\ntest frames (second half):", len(tp), "positives,", len(tn), "negatives")
print("AUC from location alone, all negatives:", round(auc(tp, [s for s, _ in tn]), 3))
print("AUC from location alone, negatives inside the positives' region:",
      round(auc(tp, [s for s, i in tn if i]), 3))
