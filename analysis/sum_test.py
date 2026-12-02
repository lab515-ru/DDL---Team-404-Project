import json, os, statistics as st
P = os.environ["P"]
groups = {"ViT-L": ["test_bl_s2", "test_bl_s3"], "ViT-B": ["test_vb_s2", "test_vb_s3"]}
for g, runs in groups.items():
    ev = []
    for r in runs:
        try:
            ev.append(json.load(open(f"{P}/logs/{r}/eval_multi.json")))
        except FileNotFoundError:
            print(r, "missing")
    if not ev:
        continue
    print("==", g, "runs", len(ev), "(macro = mean over the 5 MMPTRACK scenes only)")
    for t in ("0.5", "0.6", "0.7"):
        v = [e["macro_f1"][t] for e in ev]
        print(f"  macro @{t}:", [round(x, 3) for x in v], "mean", round(st.mean(v), 3))
    for d in ev[0]["domains"]:
        x = [e["domains"][d]["by_threshold"]["0.6"] for e in ev]
        print("   ", d.ljust(20), "@0.6  F1", [round(i["f1"], 3) for i in x],
              "P", [round(i["precision"], 3) for i in x], "R", [round(i["recall"], 3) for i in x])
