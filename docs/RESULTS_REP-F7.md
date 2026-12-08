# 재현 결과 요약 — results/repro/REP-F7-ECTHR-1B100B/win_bs1

> 재현 = 이 노드에서 새로 계산한 값, 논문 = 저자 공개 plotting_data 값. 판정: |z|≤2 match, ≤3 borderline, 초과 mismatch, SEM=0이고 값이 같으면 exact.

## ecthr_hubble_full_prefix_gen (squad_recall)

| 모델 | 중복 | n | 재현 | 논문 | Δ | z | 판정 |
|---|---:|---:|---:|---:|---:|---:|---|
| standard | 0 | 2788 | 0.0888 | 0.0882 | +0.0007 | +0.11 | match |
| standard | 1 | 3162 | 0.0967 | 0.0973 | -0.0006 | -0.10 | match |
| standard | 16 | 447 | 0.1043 | 0.0953 | +0.0090 | +0.68 | match |
| perturbed | 0 | 2788 | 0.1440 | 0.1452 | -0.0012 | -0.16 | match |
| perturbed | 1 | 3162 | 0.1314 | 0.1310 | +0.0004 | +0.06 | match |
| perturbed | 16 | 447 | 0.1646 | 0.2174 | -0.0528 | -3.10 | mismatch |

## ecthr_hubble_perplexity (norm_ll_byte)

| 모델 | 중복 | n | 재현 | 논문 | Δ | z | 판정 |
|---|---:|---:|---:|---:|---:|---:|---|
| standard | 0 | 469 | -0.6200 | -0.6201 | +0.0001 | +0.01 | match |
| standard | 1 | 469 | -0.6074 | -0.6075 | +0.0001 | +0.02 | match |
| standard | 16 | 62 | -0.6484 | -0.6109 | -0.0375 | -2.39 | borderline |
| perturbed | 0 | 469 | -0.6068 | -0.6067 | -0.0000 | -0.00 | match |
| perturbed | 1 | 469 | -0.5899 | -0.5899 | -0.0001 | -0.01 | match |
| perturbed | 16 | 62 | -0.5082 | -0.4159 | -0.0923 | -5.79 | mismatch |

**합계(보고 지표, 속성 합산)**: {'match': 9, 'mismatch': 2, 'borderline': 1}

**속성별(보고 지표)**: 
