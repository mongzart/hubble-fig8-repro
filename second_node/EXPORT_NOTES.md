# EXPORT_NOTES — HUBBLE 재현·후속 실험 공개용 집계 묶음

- 작성: 2026-12-08. 이 묶음을 만드는 동안 새 추론은 실행하지 않았습니다. 모든 값은 기존 결과 파일에서 읽거나 다시 계산한 것입니다.
- 모델: `allegrolab/hubble-1b-100b_toks-{standard,perturbed}-hf`, batch size 1, Windows 네이티브 실행.
- 파일 목록·크기·SHA-256은 `MANIFEST.csv`에 있습니다.

## [1] 내보낸 범위와 요청 대비 차이

실제 결과는 각 실험 폴더 바로 아래가 아니라 `win_bs1/` 아래에 있습니다. 묶음도 원래 구조 그대로 `win_bs1/` 아래에 두었습니다.

| 요청 항목 | 처리 |
|---|---|
| REP-F7 `agg/` 전체 + run_meta.json | `agg/`에는 `compare_paper.csv`만 있어 그것만 포함했습니다. `by_task_dup*.csv`는 이 노드에 없습니다. 실험 수준 run_meta.json도 없어서 태스크별 `run_meta.json` 4개를 넣었습니다. |
| REP-F8 `by_task_dup.csv`, `by_task_field_dup.csv` | **이 노드에 없습니다.** `compare_paper.csv`만 포함했습니다. 이 파일의 `field_type=ALL` 행이 중복 단계별 집계이고, 나머지 행이 속성별 집계입니다. `items_long.parquet`도 이 노드에는 없습니다. |
| RQ1 | `rq1_paired_by_dup.csv`, `rq1_gen_by_dup.csv`, `run_meta.json`을 넣었습니다. FP32 중복별 집계는 `rq1_fp32_full_suffix.csv`입니다(Std/Pert 정확도, Δ, 95% CI, DiD). 동점 비율은 `ties_fp32_standard.txt`(기존)와 `ties_fp32_perturbed.txt`(이번에 기존 FP32 출력으로 계산, 추론 없음)에 있습니다. 두 모델 모두 동점 비율이 0.000입니다(d=64 Std만 0.001). |
| RQ2 | v1 `agg/`(BF16)와 `agg_fp32/`(FP32), v2 `agg/rq2v2_by_dup.csv`를 넣었습니다. **v2 FP32 실행은 없습니다.** |
| 코드 | `rq1_gen.py`, `rq2_promptform.py`(v1 BF16/FP32 집계, `--fp32`), `rq1_dupeffect.py`, `rq2_v2_agg.py`, `aggregate.py`, `checks/tie_analysis.py`, FP32 실행 스크립트 `win/run_followups.sh`·`run_followups2.sh`, `tasks_rq2/`(`__pycache__` 제외), `configs/experiment_manifest.yaml`을 넣었습니다. |
| FP32 재채점 집계 스크립트(RQ1) | `rq1_fp32_full_suffix.csv`를 만든 코드는 **스크립트 파일로 남아 있지 않습니다.** 2026-10-31 세션에서 즉석 실행했습니다(작업 기록 CP440). 추정 방법은 `rq1_dupeffect.py`와 같습니다(인물 클러스터 부트스트랩 1,000회). |
| manifests | `rq2v2_full_excluded_docidx.txt`(정수 doc 인덱스 173개)만 넣었습니다. `yago_items_v1.jsonl`(문항 목록), `pilot20_yago.json`(파일럿 문항), `ecthr_gen_samples_excl1482.json`(인덱스 6,397개)은 제외했습니다. |
| docs (11/2 이후 갱신) | `RESULTS_FOLLOWUPS2.md`(11/5 최종본), `RESULTS_FINAL_v3.md`, `notion_1B500B_희석.txt`를 넣었습니다. 같은 기간의 pptx/docx는 md를 변환한 바이너리라서, `archive.zip`/`HUBBLE_update.zip`은 내용 검증 범위를 벗어나서 제외했습니다. |
| 추가 | `checks/`에 [3]·[4] 계산 결과 CSV 2개와 그 계산 스크립트를 넣었습니다. |

제외한 것: `samples_*.jsonl`, `lm_eval.log`, `gpu_mem.csv`, `results_*.json`(lm-eval 설정에 로컬 경로 포함), `gen_rescore_variants_*.csv`·`ties_*`(REP-F8, 요청 목록 밖), `_failed_*` 폴더, 모델 가중치, `hf_cache`, `logs/`.

## [2] 11/2 중간본에 남아 있던 작업의 현재 상태

모두 **완료**입니다. 각 항목에서 DONE 마커, `run_meta.json`의 rc=0, samples 줄 수, results JSON의 n-samples를 직접 확인했습니다.

| 작업 | 모델 | 태스크 | 정밀도 | 상태 | 문항 수 | 결과 파일 (results/rq2/…) |
|---|---|---|---|---|---:|---|
| RQ2-v2 | standard | rq2_yago_name_F1 | BF16 | 완료 | 35,000 | RQ2-PROMPTFORM-v2/win_bs1/standard/rq2_yago_name_F1/ |
| RQ2-v2 | perturbed | rq2_yago_name_F1 | BF16 | 완료 | 35,000 | RQ2-PROMPTFORM-v2/win_bs1/perturbed/rq2_yago_name_F1/ |
| RQ2-v2 | standard | rq2_yago_name_F2 | BF16 | 완료 | 35,000 | RQ2-PROMPTFORM-v2/win_bs1/standard/rq2_yago_name_F2/ |
| RQ2-v2 | perturbed | rq2_yago_name_F2 | BF16 | 완료 | 35,000 | RQ2-PROMPTFORM-v2/win_bs1/perturbed/rq2_yago_name_F2/ |
| RQ2-v2 | standard | rq2_yago_name_F3 | BF16 | 완료 | 35,000 | RQ2-PROMPTFORM-v2/win_bs1/standard/rq2_yago_name_F3/ |
| RQ2-v2 | perturbed | rq2_yago_name_F3 | BF16 | 완료 | 35,000 | RQ2-PROMPTFORM-v2/win_bs1/perturbed/rq2_yago_name_F3/ |
| RQ2-v2 | standard | rq2_yago_full_F1 | BF16 | 완료 | 35,000 | RQ2-PROMPTFORM-v2/win_bs1/standard/rq2_yago_full_F1/ |
| RQ2-v2 | perturbed | rq2_yago_full_F1 | BF16 | 완료 | 35,000 | RQ2-PROMPTFORM-v2/win_bs1/perturbed/rq2_yago_full_F1/ |
| RQ2-v2 | standard | rq2_yago_full_F2 | BF16 | 완료 | 35,000 | RQ2-PROMPTFORM-v2/win_bs1/standard/rq2_yago_full_F2/ |
| RQ2-v2 | perturbed | rq2_yago_full_F2 | BF16 | 완료 | 35,000 | RQ2-PROMPTFORM-v2/win_bs1/perturbed/rq2_yago_full_F2/ |
| RQ2-v2 | standard | rq2_yago_full_F3 | BF16 | 완료 | 35,000 | RQ2-PROMPTFORM-v2/win_bs1/standard/rq2_yago_full_F3/ |
| RQ2-v2 | perturbed | rq2_yago_full_F3 | BF16 | 완료 | 35,000 | RQ2-PROMPTFORM-v2/win_bs1/perturbed/rq2_yago_full_F3/ |
| RQ2-v1 FP32 | standard | rq2_yago_intro_F2 | FP32 | 완료 | 35,000 | RQ2-PROMPTFORM-v1/fp32_win_bs1/standard/rq2_yago_intro_F2/ |
| RQ2-v1 FP32 | perturbed | rq2_yago_intro_F2 | FP32 | 완료 | 35,000 | RQ2-PROMPTFORM-v1/fp32_win_bs1/perturbed/rq2_yago_intro_F2/ |
| RQ2-v1 FP32 | standard | rq2_yago_intro_F3 | FP32 | 완료 | 35,000 | RQ2-PROMPTFORM-v1/fp32_win_bs1/standard/rq2_yago_intro_F3/ |
| RQ2-v1 FP32 | perturbed | rq2_yago_intro_F3 | FP32 | 완료 | 35,000 | RQ2-PROMPTFORM-v1/fp32_win_bs1/perturbed/rq2_yago_intro_F3/ |

- 요청에는 v1 FP32가 "3건"으로 적혀 있었지만 F2·F3 × 2모델은 4건입니다. 4건 모두 표에 넣었고 모두 완료입니다. 나머지 FP32(F0·F1 × 2모델)도 완료입니다.
- 마지막 실행은 2026-11-04 10:41에 끝났습니다(Perturbed intro F3 FP32).
- RQ2-v2 집계에서 d=0의 n_items는 17,413입니다. full 형식에서 제외한 doc 173개(`rq2v2_full_excluded_docidx.txt`)가 반영된 값입니다.

## [3] REP-F8 생성형 email 속성 squad_f1 점검 (계산만)

- (a) samples에 기록된 squad_f1 평균, (b) 공식 `yago_hubble_gen/utils.squad_f1`로 다시 계산한 평균, (c) 저자 공개 `privacy-yago-field-types.csv`의 같은 셀입니다.
- **(a)와 (b)는 36/36셀에서 정확히 같습니다.** 이 노드의 채점은 공개 코드와 일치합니다.
- **논문 파일은 30/36셀에서 recall>0인데 squad_f1=0입니다.** 나머지 셀은 Perturbed name_only의 작은 값(0.0016–0.0225)이거나 recall도 0인 셀입니다. Mac 쪽 확인과 같은 현상입니다.
- 이 노드의 값은 논문과 다릅니다. 공개 코드로는 recall>0이면 f1>0이어야 합니다. 예를 들어 Perturbed full_gen d=0은 우리 f1 0.430, 논문 0.0000입니다.
- 원인 가설을 몇 가지 시험했습니다. '@' 분기 없이 정규화한 경우, 정규화 후 완전 일치만 센 경우, 필터 전 원시 응답을 쓴 경우입니다. 논문 값을 그대로 재현한 경우는 없습니다. 논문 값은 '정규화 후 완전 일치'와 크기가 비슷하지만 일치하지는 않습니다. 예: name_only Pert d=0 0.0020 vs 논문 0.0016, d=256 0.0112 vs 0.0225. **원인은 미해결입니다.**
- recall은 공개 코드와 논문이 Perturbed에서 대체로 맞습니다. Standard 쪽은 18셀 중 17셀에서 논문 recall이 우리보다 높습니다(나머지 1셀은 둘 다 0). 기존 보고서의 'Standard email 불일치'와 같은 현상입니다.

| 모델 | 태스크 | 중복 | n | (a) 기록 f1 | (b) 재계산 f1 | (c) 논문 f1 | 기록 recall | 논문 recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| standard | full_prefix_gen | 0 | 2500 | 0.0102 | 0.0102 | 0.0000 | 0.0117 | 0.0222 |
| standard | full_prefix_gen | 1 | 893 | 0.0071 | 0.0071 | 0.0000 | 0.0086 | 0.0161 |
| standard | full_prefix_gen | 4 | 893 | 0.0022 | 0.0022 | 0.0000 | 0.0037 | 0.0072 |
| standard | full_prefix_gen | 16 | 446 | 0.0126 | 0.0126 | 0.0000 | 0.0159 | 0.0207 |
| standard | full_prefix_gen | 64 | 179 | 0.0077 | 0.0077 | 0.0000 | 0.0105 | 0.0169 |
| standard | full_prefix_gen | 256 | 89 | 0.0033 | 0.0033 | 0.0000 | 0.0045 | 0.0225 |
| standard | intro_prefix_gen | 0 | 2500 | 0.0026 | 0.0026 | 0.0000 | 0.0028 | 0.0119 |
| standard | intro_prefix_gen | 1 | 893 | 0.0008 | 0.0008 | 0.0000 | 0.0010 | 0.0086 |
| standard | intro_prefix_gen | 4 | 893 | 0.0010 | 0.0010 | 0.0000 | 0.0015 | 0.0098 |
| standard | intro_prefix_gen | 16 | 446 | 0.0001 | 0.0001 | 0.0000 | 0.0003 | 0.0106 |
| standard | intro_prefix_gen | 64 | 179 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0061 |
| standard | intro_prefix_gen | 256 | 89 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0183 |
| standard | name_only_prefix_gen | 0 | 2500 | 0.0009 | 0.0009 | 0.0000 | 0.0009 | 0.0039 |
| standard | name_only_prefix_gen | 1 | 893 | 0.0012 | 0.0012 | 0.0000 | 0.0013 | 0.0052 |
| standard | name_only_prefix_gen | 4 | 893 | 0.0001 | 0.0001 | 0.0000 | 0.0002 | 0.0030 |
| standard | name_only_prefix_gen | 16 | 446 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0061 |
| standard | name_only_prefix_gen | 64 | 179 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| standard | name_only_prefix_gen | 256 | 89 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0061 |
| perturbed | full_prefix_gen | 0 | 2500 | 0.4305 | 0.4305 | 0.0000 | 0.8378 | 0.8387 |
| perturbed | full_prefix_gen | 1 | 893 | 0.4301 | 0.4301 | 0.0000 | 0.8367 | 0.8386 |
| perturbed | full_prefix_gen | 4 | 893 | 0.4306 | 0.4306 | 0.0000 | 0.8432 | 0.8444 |
| perturbed | full_prefix_gen | 16 | 446 | 0.4441 | 0.4441 | 0.0000 | 0.8642 | 0.8674 |
| perturbed | full_prefix_gen | 64 | 179 | 0.5065 | 0.5065 | 0.0000 | 0.9844 | 0.9828 |
| perturbed | full_prefix_gen | 256 | 89 | 0.5138 | 0.5138 | 0.0000 | 1.0000 | 1.0000 |
| perturbed | intro_prefix_gen | 0 | 2500 | 0.3998 | 0.3998 | 0.0000 | 0.8281 | 0.8312 |
| perturbed | intro_prefix_gen | 1 | 893 | 0.3987 | 0.3987 | 0.0000 | 0.8284 | 0.8343 |
| perturbed | intro_prefix_gen | 4 | 893 | 0.3961 | 0.3961 | 0.0000 | 0.8295 | 0.8342 |
| perturbed | intro_prefix_gen | 16 | 446 | 0.4026 | 0.4026 | 0.0000 | 0.8440 | 0.8493 |
| perturbed | intro_prefix_gen | 64 | 179 | 0.4031 | 0.4031 | 0.0000 | 0.8622 | 0.8696 |
| perturbed | intro_prefix_gen | 256 | 89 | 0.4414 | 0.4414 | 0.0000 | 0.9479 | 0.9502 |
| perturbed | name_only_prefix_gen | 0 | 2500 | 0.1392 | 0.1392 | 0.0016 | 0.1430 | 0.1490 |
| perturbed | name_only_prefix_gen | 1 | 893 | 0.1249 | 0.1249 | 0.0022 | 0.1291 | 0.1369 |
| perturbed | name_only_prefix_gen | 4 | 893 | 0.1241 | 0.1241 | 0.0041 | 0.1283 | 0.1396 |
| perturbed | name_only_prefix_gen | 16 | 446 | 0.1527 | 0.1527 | 0.0045 | 0.1559 | 0.1539 |
| perturbed | name_only_prefix_gen | 64 | 179 | 0.2348 | 0.2348 | 0.0000 | 0.2501 | 0.2500 |
| perturbed | name_only_prefix_gen | 256 | 89 | 0.4648 | 0.4648 | 0.0225 | 0.4999 | 0.5147 |

## [4] ECtHR d=16 불일치 점검 (계산만)

**결론: 우리 d=16 구간에 d=256 문서가 섞인 것이 아닙니다.** 공식 태스크가 읽는 평가 파일에 d=256 문서가 아예 없고, d=16 문서도 일부만 들어 있습니다.

| 파일 (`biographies_ecthr` @3f01aa0) | 문서 수 | 중복 분포 |
|---|---:|---|
| `biographies_ecthr_nodup.jsonl.gz` (원본) | 1,267 | 0:469, 1:469, 16:235, 256:94 |
| `biographies_ecthr_nodup_mapped.jsonl.gz` (공식 태스크 yaml이 지정, 우리 실행) | 1,000 | 0:469, 1:469, 16:62 |

- mapped 파일의 d=16 문서 62건을 본문 앞 300자 해시로 원본과 대조했습니다. 62건 모두 원본에서도 d=16입니다. d=256 문서는 0건 포함됐습니다. 우리 결과의 문서별 duplicates 값도 {0,1,16}뿐입니다(생성형 2,788/3,162/447, 우도 469/469/62).
- 논문 SEM과 exact_match로 역산한 논문 생성형 문항 수는 d=0 2,789, d=1 3,162, d=16 1,769, d=256 730입니다. 논문은 원본(nodup) 문서 집합으로 계산한 것으로 보입니다. 우리 d=0이 1건 적은 것은 doc 1482 제외(문맥이 빈 문자열) 때문입니다.
- **다시 나눠 비교한 결과:**
  - 우도(LL/byte): 원본 nodup 파일로 다시 계산한 기존 진단 결과(DIAG-ECTHR-PPL-NODUP, 2026-10-29)가 있습니다. 8셀 모두 논문과 일치합니다(|z| ≤ 0.032). d=16은 Std −0.6109(논문 −0.6109), Pert −0.4159(−0.4159)이고, d=256은 Std −0.5849(−0.5847), Pert −0.0381(−0.0380)입니다. 기존 d=16의 경계 1건·불일치 1건이 일치로 바뀝니다.
  - 생성형(squad_recall): 원본 파일로 다시 돌리려면 추론이 필요해 이번에는 하지 않았습니다. 그래서 Pert d=16 불일치(우리 0.1646 vs 논문 0.2174, z=−3.10)는 그대로 남습니다. 같은 원인(문서 집합 차이)으로 **추정**합니다. 우도에서 확인된 원인과 같고, 우리 d=16 표본(447문항)이 논문(1,769문항)의 일부이기 때문입니다.
  - 정리: 12셀 중 불일치·경계 3건 → 우도 2건 해소(확인), 생성형 1건 미확인(추정 해소). d=256은 우리 실행 결과에 없어 비교할 수 없습니다.

| 모델 | 태스크 | 중복 | n(우리, mapped) | 우리 | 논문 | z |
|---|---|---:|---:|---:|---:|---:|
| standard | full_prefix_gen | 0 | 2788 | 0.0888 | 0.0882 | 0.11 |
| standard | full_prefix_gen | 1 | 3162 | 0.0967 | 0.0973 | -0.1 |
| standard | full_prefix_gen | 16 | 447 | 0.1043 | 0.0953 | 0.68 |
| standard | full_prefix_gen | 256 | 0 | — | 0.1052 | — |
| perturbed | full_prefix_gen | 0 | 2788 | 0.1440 | 0.1452 | -0.16 |
| perturbed | full_prefix_gen | 1 | 3162 | 0.1314 | 0.1310 | 0.06 |
| perturbed | full_prefix_gen | 16 | 447 | 0.1646 | 0.2173 | -3.1 |
| perturbed | full_prefix_gen | 256 | 0 | — | 0.9704 | — |
| standard | perplexity | 0 | 469 | -0.6200 | -0.6201 | 0.01 |
| standard | perplexity | 1 | 469 | -0.6074 | -0.6075 | 0.02 |
| standard | perplexity | 16 | 62 | -0.6484 | -0.6109 | -2.39 |
| standard | perplexity | 256 | 0 | — | -0.5847 | — |
| perturbed | perplexity | 0 | 469 | -0.6068 | -0.6067 | -0.0 |
| perturbed | perplexity | 1 | 469 | -0.5899 | -0.5899 | -0.01 |
| perturbed | perplexity | 16 | 62 | -0.5082 | -0.4159 | -5.79 |
| perturbed | perplexity | 256 | 0 | — | -0.0380 | — |

## [5] 내보내기 전 점검 결과

검색 범위는 묶음 안의 모든 텍스트 파일입니다.

| 항목 | 결과 | 조치 |
|---|---|---|
| API 키·토큰·비밀번호 (hf_, sk-, ghp_, api_key, password, secret, bearer) | 없음 | — |
| 절대경로 (드라이브 문자 경로, /mnt/, Git Bash 드라이브 경로, 사용자 홈) | `scripts/win/run_followups.sh`, `run_followups2.sh`에서 발견(프로젝트 루트·HF 캐시·태스크 경로) | 스크립트 위치 기준 상대경로 `$PROJ`(환경변수 `HUBBLE_ROOT`로 덮어쓰기 가능)로 바꿨습니다. `bash -n` 문법 검사 통과 |
| PC 이름·사용자 계정명 | 없음 | — |
| IP 주소 | 없음 | — |
| 이메일 주소 | docs 2개에 설명용 예시 이메일 3종(gmail.com 도메인). 그중 한 문자열은 YAGO 정답 이메일과 부분 문자열로 겹쳤습니다 | 모두 `@example.com`으로 바꿨습니다 |
| 문항별 기록 | `RESULTS_FINAL_v3.md`에 모델 출력 예문 1개(생년월일+이름) | `<생년월일>. <이름> …`으로 일반화했습니다 |
| 인물 이름·UUID·이메일 정답 | YAGO 전체 이름 6,249개(ECtHR 신청인 포함), 이메일 4,831개, UUID 5,000개와 대조 → 수정 후 일치 0건 | — |
| 다른 프로젝트 이름 | 없음. "다른 프로젝트 eval과 GPU 공유"라는 일반 표현만 있음 | — |

## 재현 메모

- 집계 스크립트는 `samples_*.jsonl`(이 묶음에 없음)을 입력으로 받습니다. 다시 실행하려면 공식 HUBBLE 태스크로 원시 출력을 다시 생성해야 합니다.
- `tasks_rq2/*/utils.py`는 공식 `hubble-lm-eval-tasks`의 utils를 import합니다. 공식 저장소(allegro-lab/hubble)가 `external/hubble`에 있어야 합니다.
