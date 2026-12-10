"""RQ1-DUPEFFECT-v1: 같은 문항에 대한 Standard/Perturbed 대응 비교로 중복 노출의 추가 효과를 추정한다.

입력: 재현 실행의 선택형 샘플 로그(읽기 전용). 출력: results/rq1/RQ1-DUPEFFECT-v1/
사용법: python scripts/rq1_dupeffect.py results/repro/REP-F8-YAGO-1B100B/win_bs1

산출 지표(태스크 x 중복 단계):
  acc_std, acc_pert, delta = acc_pert - acc_std (공식 첫 인덱스 동점 처리)
  delta_rand: 동점을 균등 무작위로 처리했을 때의 기대 정답률 차이
  mcnemar b/c와 정확 이항 양측 p값 (b: Std만 정답, c: Pert만 정답)
  did = delta_d - delta_0, did_rand = delta_rand_d - delta_rand_0
  인물(bio_idx) 단위 클러스터 부트스트랩 95% CI (delta, delta_rand, did, did_rand)
"""
import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

TASKS = [
    "yago_hubble_full_prefix_full_suffix",
    "yago_hubble_full_prefix_no_suffix",
    "yago_hubble_intro_prefix_no_suffix",
    "yago_hubble_name_only_prefix_no_suffix",
]
DUPS = [0, 1, 4, 16, 64, 256]
N_BOOT = 1000
SEED = 20261029


def load(run_dir, variant, task):
    path = glob.glob(os.path.join(run_dir, variant, task, "*", "samples_*.jsonl"))[0]
    out = {}
    for line in open(path, encoding="utf-8"):
        s = json.loads(line)
        ll = [float(x[0]) for x in s["filtered_resps"]]
        gold = int(s["doc"]["answer_idx"])
        top = max(ll)
        winners = [i for i, v in enumerate(ll) if v == top]
        out[s["doc_id"]] = (
            int(s["doc"]["duplicates"]),
            float(winners[0] == gold),
            (1.0 / len(winners)) if gold in winners else 0.0,
        )
    return out


def binom_two_sided(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main(run_dir):
    out_dir = "results/rq1/RQ1-DUPEFFECT-v1"
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = []
    for task in TASKS:
        S, P = load(run_dir, "standard", task), load(run_dir, "perturbed", task)
        ids = sorted(set(S) & set(P))
        assert len(ids) == 35000, (task, len(ids))
        bios = sorted({i // 7 for i in ids})
        # 인물별·중복단계별 합계 (인물은 하나의 중복 단계에 속함)
        per_bio = defaultdict(lambda: np.zeros(5))  # n, std_off, pert_off, std_rand, pert_rand
        dup_of_bio = {}
        for i in ids:
            d, so, sr = S[i]
            _, po, pr = P[i]
            v = per_bio[i // 7]
            v += (1, so, po, sr, pr)
            dup_of_bio[i // 7] = d
        bio_arr = np.array(bios)
        mat = np.stack([per_bio[b] for b in bios])
        dup_arr = np.array([dup_of_bio[b] for b in bios])

        def stats(m, dup_vec):
            res = {}
            for d in DUPS:
                sub = m[dup_vec == d].sum(axis=0)
                n = sub[0]
                res[d] = (sub[2] / n - sub[1] / n, sub[4] / n - sub[3] / n)
            return res

        point = stats(mat, dup_arr)
        # 클러스터 부트스트랩: 중복 단계 안에서 인물을 복원추출
        boot = {d: [] for d in DUPS}
        idx_by_dup = {d: np.where(dup_arr == d)[0] for d in DUPS}
        for _ in range(N_BOOT):
            pick = np.concatenate([rng.choice(idx_by_dup[d], size=len(idx_by_dup[d]), replace=True) for d in DUPS])
            st = stats(mat[pick], dup_arr[pick])
            for d in DUPS:
                boot[d].append((st[d][0], st[d][1], st[d][0] - st[0][0], st[d][1] - st[0][1]))
        for d in DUPS:
            sel = [i for i in ids if S[i][0] == d]
            n = len(sel)
            acc_s = sum(S[i][1] for i in sel) / n
            acc_p = sum(P[i][1] for i in sel) / n
            b = sum(1 for i in sel if S[i][1] == 1 and P[i][1] == 0)
            c = sum(1 for i in sel if S[i][1] == 0 and P[i][1] == 1)
            B = np.array(boot[d])
            lo, hi = np.percentile(B, 2.5, axis=0), np.percentile(B, 97.5, axis=0)
            delta, delta_r = point[d]
            rows.append({
                "experiment": "RQ1-DUPEFFECT-v1", "task": task, "duplicates": d, "n_items": n,
                "n_persons": int((dup_arr == d).sum()),
                "acc_std": round(acc_s, 6), "acc_pert": round(acc_p, 6),
                "delta": round(delta, 6), "delta_ci": f"[{lo[0]:.4f},{hi[0]:.4f}]",
                "delta_rand": round(delta_r, 6), "delta_rand_ci": f"[{lo[1]:.4f},{hi[1]:.4f}]",
                "did": round(delta - point[0][0], 6), "did_ci": f"[{lo[2]:.4f},{hi[2]:.4f}]",
                "did_rand": round(delta_r - point[0][1], 6), "did_rand_ci": f"[{lo[3]:.4f},{hi[3]:.4f}]",
                "mcnemar_b_std_only": b, "mcnemar_c_pert_only": c, "mcnemar_p": binom_two_sided(b, c),
            })
        print(f"done {task}")
    path = os.path.join(out_dir, "rq1_paired_by_dup.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    meta = {"experiment": "RQ1-DUPEFFECT-v1", "source_run": run_dir, "n_boot": N_BOOT, "seed": SEED,
            "tie_rule_official": "first index (lm-eval argmax)", "tie_rule_rand": "uniform expectation",
            "note": "BF16 loglik 재사용. FP32 재채점은 미실행"}
    json.dump(meta, open(os.path.join(out_dir, "run_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1])
