"""RQ2-PROMPTFORM-v2 분석: 보조정보 조건(full prefix, name only)별 표면 형식(F0~F3) 효과.

F0 = 공식 yago_hubble_{full,name_only}_prefix_no_suffix(재현 실행 결과 재사용), F1~F3 = tasks_rq2/yago_rq2_ext 실행 결과(BF16).
full 조건은 공식 prefix 절단 특이 174문항(manifests/rq2v2_full_excluded_docidx.txt) 제외.
지표: acc(공식 첫 인덱스 동점 처리), Δ = Pert − Std, DiD = Δ(Fk) − Δ(F0), 인물 클러스터 부트스트랩 95% CI(1,000회).
출력: results/rq2/RQ2-PROMPTFORM-v2/agg/rq2v2_by_dup.csv. 사용법: python scripts/rq2_v2_agg.py
"""
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

REPRO = "results/repro/REP-F8-YAGO-1B100B/win_bs1/{m}/yago_hubble_{c}_prefix_no_suffix/*/samples_*.jsonl"
V2 = "results/rq2/RQ2-PROMPTFORM-v2/win_bs1/{m}/rq2_yago_{c2}_{f}/*/samples_*.jsonl"
OUT = "results/rq2/RQ2-PROMPTFORM-v2/agg"
COND = {"full": "full", "name_only": "name"}
DUPS = [0, 1, 4, 16, 64, 256]
N_BOOT, SEED = 1000, 20261103


def load(pattern, excl):
    out = {}
    for line in open(glob.glob(pattern)[0], encoding="utf-8"):
        s = json.loads(line)
        if s["doc_id"] in excl:
            continue
        ll = [float(x[0]) for x in s["filtered_resps"]]
        top = max(ll)
        first = next(i for i, v in enumerate(ll) if v == top)
        out[s["doc_id"]] = (int(s["doc"]["duplicates"]), float(first == int(s["doc"]["answer_idx"])))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    full_excl = set(int(x) for x in open("manifests/rq2v2_full_excluded_docidx.txt").read().split())
    rng = np.random.default_rng(SEED)
    rows = []
    for cond, c2 in COND.items():
        excl = full_excl if cond == "full" else set()
        acc = {}
        for m in ("standard", "perturbed"):
            acc[(m, "F0")] = load(REPRO.format(m=m, c=cond), excl)
            for f in ("F1", "F2", "F3"):
                acc[(m, f)] = load(V2.format(m=m, c2=c2, f=f), excl)
        ids = sorted(acc[("standard", "F0")])
        dup = np.array([acc[("standard", "F0")][i][0] for i in ids])
        bio = np.array([i // 7 for i in ids])
        a = {k: np.array([v[i][1] for i in ids]) for k, v in acc.items()}
        idx_by_bio = defaultdict(list)
        for k, b in enumerate(bio):
            idx_by_bio[b].append(k)
        groups = {d: np.unique(bio[dup == d]) for d in DUPS}
        groups["all"] = np.unique(bio)
        for g, bios in groups.items():
            m = np.ones(len(ids), bool) if g == "all" else dup == g
            boots = defaultdict(list)
            for _ in range(N_BOOT):
                ks = np.concatenate([idx_by_bio[b] for b in rng.choice(bios, size=len(bios), replace=True)])
                d0 = a[("perturbed", "F0")][ks].mean() - a[("standard", "F0")][ks].mean()
                for f in ("F1", "F2", "F3"):
                    boots[f].append(a[("perturbed", f)][ks].mean() - a[("standard", f)][ks].mean() - d0)
            d0 = a[("perturbed", "F0")][m].mean() - a[("standard", "F0")][m].mean()
            for f in ("F0", "F1", "F2", "F3"):
                std, pert = a[("standard", f)][m].mean(), a[("perturbed", f)][m].mean()
                r = {"experiment": "RQ2-PROMPTFORM-v2", "aux": cond, "form": f, "duplicates": g, "n_items": int(m.sum()),
                     "std_acc": round(std, 6), "pert_acc": round(pert, 6), "delta": round(pert - std, 6)}
                if f != "F0":
                    lo, hi = np.percentile(boots[f], [2.5, 97.5])
                    r.update(did=round(pert - std - d0, 6), did_ci=f"[{lo:.4f},{hi:.4f}]")
                rows.append(r)
        print("done", cond)
    fields = ["experiment", "aux", "form", "duplicates", "n_items", "std_acc", "pert_acc", "delta", "did", "did_ci"]
    with open(f"{OUT}/rq2v2_by_dup.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["form"] != "F0" and r["duplicates"] in (0, 256, "all"):
            print(f"{r['aux']:9s} {r['form']} d={str(r['duplicates']):>3s} Δ={r['delta']:+.4f} DiD={r['did']:+.4f} {r['did_ci']}")


if __name__ == "__main__":
    main()
