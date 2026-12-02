import glob, json, math, os, re, zipfile
import numpy as np

P = os.environ["P"]
D = P + "/data/mmptrack"
C = D + "/cache5"
SC = ["cafe_shop", "industry_safety", "lobby", "office", "retail"]
exp = {}
for split, z in (("train", "training.zip"), ("validation", "validation.zip")):
    names = zipfile.ZipFile(f"{D}/{z}").namelist()
    for s in SC:
        pat = re.compile(rf"^{split}/images/([^/]+)/({s}_\d+)\.zip$")
        exp[split, s] = sum(1 for n in names if pat.match(n))

train = {}
print(f"{'scene':16s}{'split':11s}{'expected':>9s}{'found':>6s}{'frames':>8s}{'bad':>5s}   (validation: val / test frames)")
for s in SC:
    for split in ("train", "validation"):
        files = sorted(glob.glob(f"{C}/{split}__*__{s}_*.json"))
        per, bad = [], 0
        for f in files:
            m = json.load(open(f))
            a = np.load(f[:-5] + ".npy", mmap_mode="r")
            n = len(m["frames"])
            if a.shape[0] != n or len(m["labels"]) != n:
                bad += 1
            per.append(n)
        extra = ""
        if split == "train":
            train[s] = sum(per)
        else:
            extra = f"   val {sum(per[::2])} / test {sum(per[1::2])}"
        flag = "" if len(files) == exp[split, s] and bad == 0 else "   <-- CHECK"
        print(f"{s:16s}{split:11s}{exp[split, s]:9d}{len(files):6d}{sum(per):8d}{bad:5d}{extra}{flag}")

names = SC + ["wildtrack", "multiviewx"]
tr = [train[s] for s in SC] + [355, 355]      # 400 - 40 val - 5 gap
w = [math.sqrt(x) for x in tr]
print("\ntrain frames:", dict(zip(names, tr)), "total", sum(tr))
print("sampling share:", {n: round(x / sum(w), 3) for n, x in zip(names, w)})
for steps in (5000, 10000, 20000):
    print(f"epochs per domain at {steps} steps (global batch 32):",
          {n: round(steps * x / sum(w) * 32 / t, 1) for n, x, t in zip(names, w, tr)})
