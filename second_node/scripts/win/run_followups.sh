#!/usr/bin/env bash
# 후속 연구 GPU 실행 (재현 결과와 분리 저장) [Windows 네이티브], batch size 1, 전체 35,000문항
#  1) RQ2-PROMPTFORM-v1: rq2_yago_intro_F1~F3 x 2모델, BF16 (F0는 공식 intro_prefix_no_suffix 결과 재사용)
#  2) RQ1-DUPEFFECT-v1 FP32 재채점: yago_hubble_full_prefix_full_suffix x 2모델, dtype=float32
# 모델 x 태스크 단위 DONE 마커, 첫 실패 시 중단. 실행: bash scripts/win/run_followups.sh
set -uo pipefail

PROJ="${HUBBLE_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"  # 저장소 루트 (HUBBLE_ROOT로 지정 가능)
cd "$PROJ"
PY=$PROJ/envs/hubble-win/Scripts/python.exe
export HF_HOME="$PROJ/hf_cache"
export HF_HUB_DISABLE_SYMLINKS_WARNING=1  # HF_HUB_OFFLINE 사용 금지(CP15)
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
PROGRESS=logs/followups_progress.log

declare -A COMMIT=(
  [standard]=4dbee5621774cc673f602aa8da787f8ea5f5924c
  [perturbed]=2fda16ba79f0bc849315a14c6df452656eb08ed5
)

# 형식: out_root|task|dtype|include_path
JOBS=(
  "results/rq2/RQ2-PROMPTFORM-v1/win_bs1|rq2_yago_intro_F1|bfloat16|$PROJ/tasks_rq2"
  "results/rq2/RQ2-PROMPTFORM-v1/win_bs1|rq2_yago_intro_F2|bfloat16|$PROJ/tasks_rq2"
  "results/rq2/RQ2-PROMPTFORM-v1/win_bs1|rq2_yago_intro_F3|bfloat16|$PROJ/tasks_rq2"
  "results/rq1/RQ1-DUPEFFECT-v1/fp32_win_bs1|yago_hubble_full_prefix_full_suffix|float32|$PROJ/external/hubble/hubble-lm-eval-tasks"
)

echo "$(date -Is) START pid=$$" >> "$PROGRESS"
for job in "${JOBS[@]}"; do
  IFS='|' read -r OUT task dtype inc <<< "$job"
  for variant in standard perturbed; do
    repo=allegrolab/hubble-1b-100b_toks-${variant}-hf
    d=$OUT/$variant/$task
    if [ -f "$d/DONE" ]; then echo "$(date -Is) SKIP $variant $task $dtype" >> "$PROGRESS"; continue; fi
    rm -rf "$d"; mkdir -p "$d"
    nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 5 > "$d/gpu_mem.csv" &
    SMI=$!
    echo "$(date -Is) BEGIN $variant $task $dtype" >> "$PROGRESS"
    start=$(date +%s)
    "$PY" -m lm_eval --model hf \
      --model_args "pretrained=${repo},revision=step48000,dtype=${dtype}" \
      --tasks "$task" \
      --include_path "$inc" \
      --device cuda:0 --batch_size 1 \
      --output_path "$d" --write_out --show_config --log_samples --seed 0 \
      > "$d/lm_eval.log" 2>&1
    rc=$?
    end=$(date +%s)
    kill $SMI 2>/dev/null; wait $SMI 2>/dev/null
    echo "{\"variant\":\"$variant\",\"task\":\"$task\",\"repo\":\"$repo\",\"commit\":\"${COMMIT[$variant]}\",\"batch_size\":1,\"dtype\":\"$dtype\",\"platform\":\"windows-native\",\"start\":$start,\"end\":$end,\"wall_sec\":$((end-start)),\"rc\":$rc}" > "$d/run_meta.json"
    if [ $rc -eq 0 ]; then
      touch "$d/DONE"
      echo "$(date -Is) END $variant $task $dtype $((end-start))s" >> "$PROGRESS"
    else
      echo "$(date -Is) FAIL $variant $task $dtype rc=$rc $((end-start))s -> ABORT" >> "$PROGRESS"
      exit 1
    fi
  done
done
echo "$(date -Is) ALL_FINISHED" >> "$PROGRESS"
