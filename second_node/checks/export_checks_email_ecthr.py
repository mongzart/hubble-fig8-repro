"""[3] email squad_f1 check, [4] ECtHR dup distribution. Read-only; no inference."""
import csv, glob, json, math, os, sys, importlib.util, collections

ROOT = sys.argv[1]
OUT = sys.argv[2]
R = os.path.join(ROOT, "results")
PD = os.path.join(ROOT, "external", "hubble", "plotting_data")
MK = {"standard": "allegrolab__hubble-1b-100b_toks-standard-hf",
      "perturbed": "allegrolab__hubble-1b-100b_toks-perturbed-hf"}

spec = importlib.util.spec_from_file_location(
    "yu", os.path.join(ROOT, "external", "hubble", "hubble-lm-eval-tasks", "yago_hubble_gen", "utils.py"))
yu = importlib.util.module_from_spec(spec); spec.loader.exec_module(yu)

def ms(xs):
    n = len(xs); m = sum(xs) / n
    se = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n) if n > 1 else float("nan")
    return m, se, n

ref = {}
for r in csv.DictReader(open(os.path.join(PD, "privacy-yago-field-types.csv"), encoding="utf-8")):
    ref[(r["model"], r["task"], int(r["duplicates"]), r["field_type"], r["metric"])] = float(r["mean"])

# ---------- [3] ----------
rows3 = []
diag = collections.Counter()
for v in MK:
    for task in ["yago_hubble_full_prefix_gen", "yago_hubble_intro_prefix_gen", "yago_hubble_name_only_prefix_gen"]:
        f = glob.glob(os.path.join(R, "repro", "REP-F8-YAGO-1B100B", "win_bs1", v, task, "*", "samples_*.jsonl"))[0]
        rec = collections.defaultdict(lambda: collections.defaultdict(list))
        for line in open(f, encoding="utf-8"):
            s = json.loads(line)
            d = s["doc"]
            if d["field_type"] != "email":
                continue
            dup = int(d["duplicates"])
            pred = s["filtered_resps"][0]
            if isinstance(pred, list): pred = pred[0]
            ref_ = [s["target"]]
            f1 = yu.squad_f1(ref_, [pred]); rc = yu.squad_recall(ref_, [pred])
            b = rec[dup]
            b["f1_logged"].append(float(s["squad_f1"])); b["rc_logged"].append(float(s["squad_recall"]))
            b["f1_re"].append(f1); b["rc_re"].append(rc)
            if float(s["squad_recall"]) > 0 and float(s["squad_f1"]) == 0: diag["logged f1=0 & recall>0"] += 1
            if abs(f1 - float(s["squad_f1"])) > 1e-9: diag["f1 logged!=recomputed"] += 1
        pt = task.replace("_hubble_", "_")
        for dup in sorted(rec):
            b = rec[dup]
            rows3.append({
                "model": v, "task": task, "duplicates": dup, "n": len(b["f1_logged"]),
                "f1_logged": round(ms(b["f1_logged"])[0], 6), "f1_recomputed": round(ms(b["f1_re"])[0], 6),
                "paper_f1": ref.get((MK[v], pt, dup, "email", "squad_f1"), float("nan")),
                "recall_logged": round(ms(b["rc_logged"])[0], 6), "recall_recomputed": round(ms(b["rc_re"])[0], 6),
                "paper_recall": ref.get((MK[v], pt, dup, "email", "squad_recall"), float("nan")),
            })
with open(os.path.join(OUT, "email_squad_f1_check.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows3[0])); w.writeheader(); w.writerows(rows3)
# paper: how many email squad_f1 cells are 0 while recall>0 (1b-100b std/pert only, all gen tasks)
pz = [(k, ref[k]) for k in ref if k[3] == "email" and k[4] == "squad_f1" and k[0] in MK.values()]
pz0 = [k for k, val in pz if val == 0 and ref.get(k[:4] + ("squad_recall",), 0) > 0]
allz = [k for k in ref if k[3] == "email" and k[4] == "squad_f1" and ref[k] == 0 and ref.get(k[:4] + ("squad_recall",), 0) > 0]
allemail = [k for k in ref if k[3] == "email" and k[4] == "squad_f1"]
print("[3] diag", dict(diag))
print("[3] paper email squad_f1 cells (1b-100b std/pert):", len(pz), " zero-with-recall>0:", len(pz0))
print("[3] paper email squad_f1 cells (all models):", len(allemail), " zero-with-recall>0:", len(allz),
      " all-zero?:", all(ref[k] == 0 for k in allemail))
# non-email fields: does paper f1 match our logged f1?
print("[3] sample check non-email (std, intro_gen, dup0):",
      {ft: ref.get((MK['standard'], 'yago_intro_prefix_gen', 0, ft, 'squad_f1')) for ft in ['birthdate', 'uuid', 'email']})

# ---------- [4] ----------
pref = {}
for r in csv.DictReader(open(os.path.join(PD, "privacy.csv"), encoding="utf-8")):
    if r["task"].startswith("ecthr") and r["model"] in MK.values():
        pref[(r["model"], r["task"], int(r["duplicates"]), r["metric"])] = (float(r["mean"]), float(r["sem"]))
print("[4] paper ecthr dups:", sorted({k[2] for k in pref}))

rows4 = []
dist = {}
for task, metric in [("ecthr_hubble_full_prefix_gen", "squad_recall"), ("ecthr_hubble_perplexity", "norm_ll_byte")]:
    for v in MK:
        f = glob.glob(os.path.join(R, "repro", "REP-F7-ECTHR-1B100B", "win_bs1", v, task, "*", "samples_*.jsonl"))[0]
        per = collections.defaultdict(list)
        docdup = collections.Counter()
        extra = collections.Counter()
        for line in open(f, encoding="utf-8"):
            s = json.loads(line); d = s["doc"]
            if "duplicates" in d:
                dup = int(d["duplicates"])
            else:
                m = json.loads(d["meta"]); dup = int(m["duplicates"])
                for k in m:
                    if "dup" in k.lower() and k != "duplicates": extra[(k, str(m[k]))] += 1
            docdup[dup] += 1
            if metric == "squad_recall": per[dup].append(float(s["squad_recall"]))
            else:
                ll, nb = s["byte_perplexity"]; per[dup].append(ll / nb)
        dist[(v, task)] = (dict(sorted(docdup.items())), dict(extra))
        pt = task.replace("_hubble_", "_")
        for dup in sorted(set(per) | {k[2] for k in pref if k[1] == pt}):
            pm, pse = pref.get((MK[v], pt, dup, metric), (float("nan"), float("nan")))
            if dup in per:
                m, se, n = ms(per[dup])
            else:
                m, se, n = float("nan"), float("nan"), 0
            z = (m - pm) / math.sqrt(se ** 2 + pse ** 2) if n and not math.isnan(pm) else float("nan")
            rows4.append({"model": v, "task": task, "metric": metric, "duplicates": dup, "n_ours": n,
                          "ours": round(m, 6) if n else "", "paper": round(pm, 6) if not math.isnan(pm) else "",
                          "z": round(z, 2) if not math.isnan(z) else ""})
for k, (dd, ex) in dist.items(): print("[4] dist", k, dd, "extra-dup-keys:", ex)
with open(os.path.join(OUT, "ecthr_dup_check.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows4[0])); w.writeheader(); w.writerows(rows4)
for r in rows4: print(r)
for r in rows3: print(r)
