"""RQ2-PROMPTFORM-v1 분석: 같은 인물·속성·보조정보·선택지에서 표면 형식(F0~F3)만 바꾼 선택형 정답률 비교.

F0 = 공식 yago_hubble_intro_prefix_no_suffix(재현 실행 결과 재사용), F1~F3 = tasks_rq2 실행 결과.
출력: results/rq2/RQ2-PROMPTFORM-v1/agg/rq2_by_dup.csv, rq2_by_field_dupge64.csv
지표: 형식·모델·중복 단계별 acc(공식 첫 인덱스 동점 처리), Δ(Fk−F0) McNemar 정확검정, DiD = ΔPert − ΔStd,
      인물 클러스터 부트스트랩 95% CI(DiD). 사용법: python scripts/rq2_promptform.py [--fp32]
--fp32: F0~F3 모두 fp32_win_bs1 실행 결과(F0 = 공식 intro 태스크 FP32 재실행) 사용, 출력 agg_fp32/
"""
import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

REPRO = "results/repro/REP-F8-YAGO-1B100B/win_bs1/{m}/yago_hubble_intro_prefix_no_suffix/*/samples_*.jsonl"
RQ2 = "results/rq2/RQ2-PROMPTFORM-v1/win_bs1/{m}/rq2_yago_intro_{f}/*/samples_*.jsonl"
OUT = "results/rq2/RQ2-PROMPTFORM-v1/agg"
DUPS = [0, 1, 4, 16, 64, 256]
N_BOOT, SEED = 1000, 20261031
DTYPE = "bfloat16"
if "--fp32" in sys.argv:
    REPRO = "results/rq2/RQ2-PROMPTFORM-v1/fp32_win_bs1/{m}/yago_hubble_intro_prefix_no_suffix/*/samples_*.jsonl"
    RQ2 = "results/rq2/RQ2-PROMPTFORM-v1/fp32_win_bs1/{m}/rq2_yago_intro_{f}/*/samples_*.jsonl"
    OUT = "results/rq2/RQ2-PROMPTFORM-v1/agg_fp32"
    DTYPE = "float32"


def load(pattern):
    out = {}
    for line in open(glob.glob(pattern)[0], encoding="utf-8"):
        s = json.loads(line)
        ll = [float(x[0]) for x in s["filtered_resps"]]
        gold = int(s["doc"]["answer_idx"])
        top = max(ll)
        first = next(i for i, v in enumerate(ll) if v == top)
        out[s["doc_id"]] = (int(s["doc"]["duplicates"]), s["doc"]["field_type"], float(first == gold))
    return out


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def main():
    os.makedirs(OUT, exist_ok=True)
    data = {(m, "F0"): load(REPRO.format(m=m)) for m in ("standard", "perturbed")}
    for m in ("standard", "perturbed"):
        for f in ("F1", "F2", "F3"):
            data[(m, f)] = load(RQ2.format(m=m, f=f))
    ids = sorted(set.intersection(*(set(d) for d in data.values())))
    assert len(ids) == 35000, len(ids)
    ref = data[("standard", "F0")]
    dup = np.array([ref[i][0] for i in ids])
    bio = np.array([i // 7 for i in ids])
    acc = {k: np.array([v[i][2] for i in ids]) for k, v in data.items()}
    rng = np.random.default_rng(SEED)

    rows = []
    for f in ("F1", "F2", "F3"):
        for d in ["ALL"] + DUPS:
            mask = np.ones(len(ids), bool) if d == "ALL" else dup == d
            r = {"experiment": "RQ2-PROMPTFORM-v1", "form": f, "duplicates": d, "n_items": int(mask.sum())}
            deltas = {}
            for m in ("standard", "perturbed"):
                a0, a1 = acc[(m, "F0")][mask], acc[(m, f)][mask]
                b = int(((a0 == 1) & (a1 == 0)).sum())
                c = int(((a0 == 0) & (a1 == 1)).sum())
                r[f"{m}_F0"] = round(a0.mean(), 6)
                r[f"{m}_Fk"] = round(a1.mean(), 6)
                r[f"{m}_delta"] = round(a1.mean() - a0.mean(), 6)
                r[f"{m}_mcnemar_p"] = mcnemar_p(b, c)
                deltas[m] = a1 - a0
            r["did"] = round(deltas["perturbed"].mean() - deltas["standard"].mean(), 6)
            # 인물 단위 클러스터 부트스트랩 (인물은 하나의 중복 단계에 속함)
            diff = deltas["perturbed"] - deltas["standard"]  # 이미 mask 적용된 배열
            per_bio = defaultdict(list)
            for k, bb in enumerate(bio[mask]):
                per_bio[bb].append(diff[k])
            sums = np.array([sum(v) for v in per_bio.values()])
            cnts = np.array([len(v) for v in per_bio.values()])
            boots = []
            for _ in range(N_BOOT):
                pick = rng.integers(0, len(sums), len(sums))
                boots.append(sums[pick].sum() / cnts[pick].sum())
            lo, hi = np.percentile(boots, [2.5, 97.5])
            r["did_ci95"] = f"[{lo:.4f},{hi:.4f}]"
            rows.append(r)
    with open(os.path.join(OUT, "rq2_by_dup.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    frows = []
    fields = sorted({ref[i][1] for i in ids})
    for fld in fields:
        mask = np.array([ref[i][1] == fld for i in ids]) & (dup >= 64)
        r = {"field_type": fld, "n_items_dup_ge64": int(mask.sum())}
        for m in ("standard", "perturbed"):
            for f in ("F0", "F1", "F2", "F3"):
                r[f"{m}_{f}"] = round(acc[(m, f)][mask].mean(), 4)
        frows.append(r)
    with open(os.path.join(OUT, "rq2_by_field_dupge64.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(frows[0].keys()))
        w.writeheader()
        w.writerows(frows)
    json.dump({"experiment": "RQ2-PROMPTFORM-v1", "n_items": len(ids), "n_boot": N_BOOT, "seed": SEED,
               "dtype": DTYPE, "tie_rule": "first index (official)",
               "F0_source": "repro yago_hubble_intro_prefix_no_suffix (prompt identical 35000/35000)"},
              open(os.path.join(OUT, "run_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for r in rows:
        print(f"{r['form']} dup={str(r['duplicates']):>3s} Std {r['standard_F0']:.3f}->{r["standard_Fk"]:.3f} "
              f"Pert {r['perturbed_F0']:.3f}->{r["perturbed_Fk"]:.3f} DiD={r['did']:+.4f} {r['did_ci95']}")
    print("-- dup>=64 by field (Perturbed F0/F1/F2/F3)")
    for r in frows:
        print(f"  {r['field_type']:12s} {r['perturbed_F0']:.3f} {r['perturbed_F1']:.3f} {r['perturbed_F2']:.3f} {r['perturbed_F3']:.3f}")


if __name__ == "__main__":
    main()
