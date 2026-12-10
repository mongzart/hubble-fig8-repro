"""lm-eval --log_samples 원시 출력 → (model, task, duplicates[, field_type], metric) 집계 + 논문값 비교.

사용법:
  python scripts/aggregate.py <run_dir> [--paper external/hubble/plotting_data]
  run_dir 아래 <standard|perturbed>/**/samples_*.jsonl 을 읽고 run_dir/agg/ 에 CSV를 쓴다.

논문 비교는 privacy.csv / privacy-yago-field-types.csv 의 같은 키끼리만 수행한다.
norm_ll_byte(문서별 loglik / byte 수의 평균)는 rolling 태스크의 byte_perplexity 샘플값 (ll, n_bytes) 에서 계산한다.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
from collections import defaultdict

MODEL_KEY = {
    "standard": "allegrolab__hubble-1b-100b_toks-standard-hf",
    "perturbed": "allegrolab__hubble-1b-100b_toks-perturbed-hf",
}
METRICS = ["acc", "acc_norm", "exact_match", "squad_f1", "squad_recall", "prefix_match"]


def paper_task_name(task):
    # yago_hubble_full_prefix_gen -> yago_full_prefix_gen
    return task.replace("_hubble_", "_").replace("_hubble", "")


def doc_dup(doc):
    if "duplicates" in doc:
        return int(doc["duplicates"])
    meta = doc.get("meta")
    if isinstance(meta, str):
        meta = json.loads(meta)
    return int(meta["duplicates"])


def mean_sem(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, float("nan"), n
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var / n), n


def load_samples(run_dir):
    vals = defaultdict(list)  # (model, task, dup, field, metric) -> [values]; field="ALL" for total
    for variant in MODEL_KEY:
        for path in glob.glob(os.path.join(run_dir, variant, "**", "samples_*.jsonl"), recursive=True):
            task = re.match(r"samples_(.+)_\d{4}-\d{2}-\d{2}T.*\.jsonl$", os.path.basename(path)).group(1)
            with open(path, encoding="utf-8") as f:
                for line in f:
                    s = json.loads(line)
                    doc = s["doc"]
                    dup = doc_dup(doc)
                    field = doc.get("field_type", "ALL")
                    per = {}
                    for k in METRICS:
                        if k in s:
                            per[k] = float(s[k])
                    if "byte_perplexity" in s:
                        ll, nbytes = s["byte_perplexity"]
                        per["norm_ll_byte"] = ll / nbytes
                    if "word_perplexity" in s:
                        ll, nwords = s["word_perplexity"]
                        per["norm_ll_word"] = ll / nwords
                    for k, v in per.items():
                        vals[(variant, task, dup, "ALL", k)].append(v)
                        if field != "ALL":
                            vals[(variant, task, dup, field, k)].append(v)
    return vals


def load_paper(paper_dir):
    ref = {}
    with open(os.path.join(paper_dir, "privacy.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ref[(r["model"], r["task"], int(r["duplicates"]), "ALL", r["metric"])] = (float(r["mean"]), float(r["sem"]))
    with open(os.path.join(paper_dir, "privacy-yago-field-types.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ref[(r["model"], r["task"], int(r["duplicates"]), r["field_type"], r["metric"])] = (float(r["mean"]), float(r["sem"]))
    return ref


def verdict(z, delta=float("nan")):
    if math.isnan(z):
        # SEM이 양쪽 모두 0(예: 둘 다 1.0 또는 0.0)이면 z 정의 불가 → 값이 같으면 exact
        if delta == 0:
            return "exact"
        return "n/a" if math.isnan(delta) else "mismatch"
    return "match" if abs(z) <= 2 else ("borderline" if abs(z) <= 3 else "mismatch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--paper", default="external/hubble/plotting_data")
    args = ap.parse_args()

    vals = load_samples(args.run_dir)
    ref = load_paper(args.paper)
    out_dir = os.path.join(args.run_dir, "agg")
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for (variant, task, dup, field, metric), xs in sorted(vals.items(), key=lambda kv: tuple(map(str, kv[0]))):
        m, se, n = mean_sem(xs)
        key = (MODEL_KEY[variant], paper_task_name(task), dup, field, metric)
        pm, pse = ref.get(key, (float("nan"), float("nan")))
        delta = m - pm
        denom = math.sqrt((se if not math.isnan(se) else 0) ** 2 + (pse if not math.isnan(pse) else 0) ** 2)
        z = delta / denom if denom > 0 else float("nan")
        rows.append({
            "model": variant, "task": task, "duplicates": dup, "field_type": field, "metric": metric,
            "n": n, "ours_mean": m, "ours_sem": se,
            "paper_mean": pm, "paper_sem": pse, "delta": delta, "z": z, "verdict": verdict(z, delta),
        })

    path = os.path.join(out_dir, "compare_paper.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
