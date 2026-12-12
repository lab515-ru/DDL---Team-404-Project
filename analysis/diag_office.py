import json, os
P = os.environ["P"]
for run in ("base_s0", "base_s1"):
    print("==", run, "(office @0.5 @0.6 | wildtrack @0.5 | multiviewx @0.5) per validation step")
    for line in open(f"{P}/logs/{run}/eval_hist.jsonl"):
        r = json.loads(line)
        d = r["domains"]
        print(" step", r["step"], "office", round(d["mmp_office"]["f1"]["0.5"], 3),
              round(d["mmp_office"]["f1"]["0.6"], 3), "| wt", round(d["wildtrack"]["f1"]["0.5"], 3),
              "| mx", round(d["multiviewx"]["f1"]["0.5"], 3))
