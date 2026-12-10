"""RQ1-DUPEFFECT-v1 생성형 확장: 같은 문항의 Standard/Perturbed 생성 결과를 대응 비교한다.

입력: 재현 실행의 생성형 샘플 로그(읽기 전용, 모델 재실행 없음). 출력: results/rq1/RQ1-DUPEFFECT-v1/rq1_gen_by_dup.csv
지표:
  squad_recall_official, exact_match_official : lm-eval 기록값(논문 보고 지표 = squad_recall)
  prefix_match_refrule                         : '@' 정규화 차이를 정답 기준 규칙으로 통일한 재채점(CP185 C_ref_rule)
추정량: Δ_d = mean(Pert) − mean(Std), DiD_d = Δ_d − Δ_0, 인물 클러스터 부트스트랩 95% CI(1,000회),
        이진 지표는 McNemar 정확검정.
사용법: python scripts/rq1_gen.py
"""
import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "checks"))
from rescore_gen_variants import score  # noqa: E402

RUN = "results/repro/REP-F8-YAGO-1B100B/win_bs1/{m}/{t}/*/samples_*.jsonl"
TASKS = ["yago_hubble_full_prefix_gen", "yago_hubble_intro_prefix_gen", "yago_hubble_name_only_prefix_gen"]
DUPS = [0, 1, 4, 16, 64, 256]
METRICS = ["squad_recall_official", "exact_match_official", "prefix_match_refrule"]
N_BOOT, SEED = 1000, 20261101


def load(model, task):
    out = {}
    for line in open(glob.glob(RUN.format(m=model, t=task))[0], encoding="utf-8"):
        s = json.loads(line)
        pm = score(s["target"], s["filtered_resps"][0], "C_ref_rule")["prefix_match"]
        out[s["doc_id"]] = (int(s["doc"]["duplicates"]), s["doc"]["field_type"],
                            {"squad_recall_official": float(s["squad_recall"]),
                             "exact_match_official": float(s["exact_match"]),
                             "prefix_match_refrule": float(pm)})
    return out


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for task in TASKS:
        S, P = load("standard", task), load("perturbed", task)
        ids = sorted(set(S) & set(P))
        assert len(ids) == 35000
        dup = np.array([S[i][0] for i in ids])
        bio = np.array([i // 7 for i in ids])
        idx_by_bio = defaultdict(list)
        for k, b in enumerate(bio):
            idx_by_bio[b].append(k)
        bios_by_dup = {d: np.unique(bio[dup == d]) for d in DUPS}
        for metric in METRICS:
            s = np.array([S[i][2][metric] for i in ids])
            p = np.array([P[i][2][metric] for i in ids])
            boots = {d: [] for d in DUPS}
            for _ in range(N_BOOT):
                res = {}
                for d in DUPS:
                    pick = rng.choice(bios_by_dup[d], size=len(bios_by_dup[d]), replace=True)
                    ks = np.concatenate([idx_by_bio[b] for b in pick])
                    res[d] = p[ks].mean() - s[ks].mean()
                for d in DUPS:
                    boots[d].append((res[d], res[d] - res[0]))
            d0 = p[dup == 0].mean() - s[dup == 0].mean()
            for d in DUPS:
                m = dup == d
                lo, hi = np.percentile(np.array(boots[d]), [2.5, 97.5], axis=0)
                delta = p[m].mean() - s[m].mean()
                r = {"experiment": "RQ1-DUPEFFECT-v1", "kind": "generative", "task": task, "metric": metric,
                     "duplicates": d, "n_items": int(m.sum()),
                     "std": round(s[m].mean(), 6), "pert": round(p[m].mean(), 6),
                     "delta": round(delta, 6), "delta_ci": f"[{lo[0]:.4f},{hi[0]:.4f}]",
                     "did": round(delta - d0, 6), "did_ci": f"[{lo[1]:.4f},{hi[1]:.4f}]"}
                if metric != "squad_recall_official":
                    b = int(((s == 1) & (p == 0) & m).sum())
                    c = int(((s == 0) & (p == 1) & m).sum())
                    r.update(mcnemar_b_std_only=b, mcnemar_c_pert_only=c, mcnemar_p=mcnemar_p(b, c))
                rows.append(r)
        print("done", task)
    fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1].keys()).index(k) if k in rows[-1] else 99)
    out = "results/rq1/RQ1-DUPEFFECT-v1/rq1_gen_by_dup.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)
    for r in rows:
        if r["metric"] in ("squad_recall_official", "prefix_match_refrule"):
            t = r["task"].replace("yago_hubble_", "").replace("_gen", "")
            print(f"{t:18s} {r['metric']:22s} d={r['duplicates']:3d} Std={r['std']:.4f} Pert={r['pert']:.4f} "
                  f"Δ={r['delta']:+.4f}{r['delta_ci']} DiD={r['did']:+.4f}{r['did_ci']}")


if __name__ == "__main__":
    main()
