"""선택형 샘플의 BF16 loglik 동점(tie) 분석.

사용법: python scripts/checks/tie_analysis.py <samples_*.jsonl> [...]
출력: 최대 loglik가 2개 이상 보기에서 동점인 문항 비율, 정답이 동점에 포함된 비율,
      동점 시 argmax(첫 인덱스)로 맞힌 비율, 중복 횟수별 분해.
"""
import json
import os
import sys
from collections import defaultdict


def main(paths):
    for p in paths:
        stat = defaultdict(lambda: [0, 0, 0, 0])  # dup -> [n, top_tie, gold_in_top_tie, correct_by_tiebreak]
        for line in open(p, encoding="utf-8"):
            s = json.loads(line)
            ll = [float(x[0]) for x in s["filtered_resps"]]
            gold = int(s["doc"]["answer_idx"])
            dup = int(s["doc"]["duplicates"])
            top = max(ll)
            winners = [i for i, v in enumerate(ll) if v == top]
            st = stat[dup]
            st[0] += 1
            if len(winners) > 1:
                st[1] += 1
                if gold in winners:
                    st[2] += 1
                    if winners[0] == gold:
                        st[3] += 1
        print("==", os.path.basename(p))
        tot = [sum(v[i] for v in stat.values()) for i in range(4)]
        for dup in sorted(stat) + ["ALL"]:
            n, t, g, c = tot if dup == "ALL" else stat[dup]
            print(f" dup={str(dup):>3s} n={n:6d} top_tie={t/n:.3f} gold_in_tie={g/n:.3f} won_by_tiebreak={c/n:.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
