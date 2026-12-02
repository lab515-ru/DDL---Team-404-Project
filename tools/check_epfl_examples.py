import glob, json, os

P = os.environ["P"]
f = glob.glob(P + "/data/epfl_rlc/**/positions_55x45.json", recursive=True)[0]
d = os.path.dirname(f)
print("folder:", d)
print("files:", sorted(os.listdir(d)))
pos = {p["numPosition"]: {v["viewNum"]: v for v in p["views"]} for p in json.load(open(f))}
print("positions file: cells", len(pos), "ids", min(pos), "to", max(pos))
for name in sorted(os.listdir(d)):
    if not name.endswith(".json") or name.startswith("positions"):
        continue
    L = json.load(open(f"{d}/{name}"))
    print("\n==", name, "| entries:", len(L) if isinstance(L, list) else type(L).__name__)
    if not isinstance(L, list) or not L or not isinstance(L[0], dict):
        continue
    print("first entry:", json.dumps(L[0])[:700])
    same = diff = skip = 0
    ids = []
    for e in L:
        ids.append(e.get("numPosition", -1))
        for v in e.get("views", []):
            ref = pos.get(e.get("numPosition"), {}).get(v.get("viewNum"))
            if ref is None or "xmin" not in v:
                skip += 1
            elif all(v.get(k) == ref.get(k) for k in ("xmin", "ymin", "xmax", "ymax")):
                same += 1
            else:
                diff += 1
    print("cell ids", min(ids), "to", max(ids), "| view boxes equal to positions file:", same,
          "| differ:", diff, "| not comparable:", skip)
