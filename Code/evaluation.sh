#!/bin/bash
# RLinf LIBERO 평가 / rollout 수집. 컨테이너 안에서 실행.
# config 는 RLinf 기본 yaml 4개만 사용 (evaluations/libero/libero_<suite>_openpi_eval.yaml),
# 실험별 설정은 모두 hydra override 로 넘김.
#
#   host: docker exec rlinf bash /workspace/Re_implementation/Code/evaluation.sh [옵션] <suite...>
#
#   --mode eval     (기본) 고정 초기상태 500개 (task 10 x 50, is_eval True, seed 0), 20 envs x 25 epochs
#   --mode collect  학습용 무작위 초기상태 (is_eval False, seed 1), 32 envs x 48 epochs = 1,536 episodes
#   --model PATH    checkpoint 루트. <suite> 가 들어가면 suite 이름으로 치환 (예: /workspace/Re_implementation/checkpoint/<suite>/final)
#                   생략하면 Base SFT (spatial/object/goal 공용, long 별도)
#   --out DIR       결과 루트. 결과는 DIR/<suite>, 로그는 Logs/<name>_<suite>.log
#   --name NAME     로그/실험 이름 (기본: out 폴더 이름)
#   --save-rollout  rollout pickle 저장 (DIR/<suite>/collected_data/pickle_episode). collect 는 항상 저장
#   --steps N       최대 step (기본: 논문 Table 7, 240 / long 480)
#
# 예) Base 평가 + rollout 저장   : evaluation.sh --out /workspace/Re_implementation/Base --save-rollout spatial object goal long
#     학습 데이터 수집           : evaluation.sh --mode collect --out /workspace/Re_implementation/Collect spatial object goal long
#     RedFlow checkpoint 평가    : evaluation.sh --model /workspace/Re_implementation/checkpoint_paper/<suite>/final \
#                                     --out /workspace/Re_implementation/Eval_RedFlow_paper --save-rollout spatial object goal
#     저자 checkpoint 평가       : evaluation.sh --model /workspace/Re_implementation/AuthorCkpt/<suite>/final \
#                                     --out /workspace/Re_implementation/Eval_RedFlow_authorC --save-rollout spatial object goal
#
# 이 override 조합은 예전에 suite/실험마다 따로 만들던 yaml (00_make_configs.py) 과 같은 config 를 만든다.
set -u
MODE=eval; MODEL=""; OUT=""; NAME=""; SAVE=0; STEPS=""; SUITES=()
while [ $# -gt 0 ]; do
  case $1 in
    --mode) MODE=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --name) NAME=$2; shift 2 ;;
    --save-rollout) SAVE=1; shift ;;
    --steps) STEPS=$2; shift 2 ;;
    -*) echo "unknown option $1" >&2; exit 1 ;;
    *) SUITES+=("$1"); shift ;;
  esac
done
[ -n "$OUT" ] && [ ${#SUITES[@]} -gt 0 ] || { echo "usage: $0 [--mode eval|collect] [--model PATH] --out DIR [--save-rollout] <suite...>" >&2; exit 1; }
NAME=${NAME:-$(basename "$OUT")}
case $MODE in
  eval)    ENVS=20; EPOCHS=25; IS_EVAL=True;  SEED=0 ;;
  collect) ENVS=32; EPOCHS=48; IS_EVAL=False; SEED=1; SAVE=1 ;;
  *) echo "--mode eval|collect" >&2; exit 1 ;;
esac
# 4 GPU 기준. 25 envs/GPU 는 MuJoCo EGL + pi0 추론으로 24GB OOM -> 5(eval) / 8(collect) envs/GPU.
# is_eval 초기상태 pool 은 rank 당 125개라 eval 의 envs/rank 는 125의 약수여야 같은 500개를 정확히 1번씩 돈다.

source /opt/venv/openpi/bin/activate
cd /workspace/RLinf
L=/workspace/Re_implementation/Logs
mkdir -p $L
for s in "${SUITES[@]}"; do
  if [ "$s" = long ]; then base=RLinf-Pi0-LIBERO-Long-SFT; st=${STEPS:-480}
  else base=RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT; st=${STEPS:-240}; fi
  model=${MODEL:-/workspace/ckpt/Basepolicy/$base}; model=${model//<suite>/$s}
  out=$OUT/$s
  exp=${NAME}_$s
  args=(
    runner.logger.log_path=$out runner.logger.experiment_name=$exp
    rollout.model.model_path=$model
    env.eval.total_num_envs=$ENVS env.eval.rollout_epoch=$EPOCHS
    env.eval.auto_reset=False env.eval.ignore_terminations=False        # env 당 epoch 당 1 episode, 성공 시 종료
    env.eval.max_episode_steps=$st env.eval.max_steps_per_rollout_epoch=$st
    env.eval.use_ordered_reset_state_ids=False env.eval.is_eval=$IS_EVAL env.eval.seed=$SEED
    env.eval.video_cfg.save_video=False
    +rollout.model.openpi_data.norm_stats_path=/workspace/ckpt/Basepolicy/$base/physical-intelligence/libero/norm_stats.json
  )
  [ $SAVE = 1 ] && args+=(
    +env.eval.data_collection.enabled=True +env.eval.data_collection.save_dir=$out/collected_data
    +env.eval.data_collection.export_format=pickle_episode +env.eval.data_collection.only_success=False
    +env.eval.data_collection.robot_type=panda +env.eval.data_collection.fps=10
  )
  [ "${DRY_RUN:-0}" = 1 ] && { echo "libero_${s}_openpi_eval ${args[*]}"; continue; }
  echo "[$(date '+%F %T')] start ${exp} -> ${out} (mode=$MODE model=$model steps=$st save=$SAVE)" | tee -a $L/progress.log
  bash evaluations/run_eval.sh libero libero_${s}_openpi_eval "${args[@]}" > $L/${exp}.log 2>&1
  rc=$?
  grep -q "OutOfMemoryError\|Traceback" $L/${exp}.log && rc="${rc} (error in log)"
  echo "[$(date '+%F %T')] done  ${exp} (exit ${rc}) $(grep -o 'success_once=[0-9.]*' ${out}/metrics.log 2>/dev/null | tail -1)" \
    | tee -a $L/progress.log
  ray stop --force > /dev/null 2>&1 || true
  sleep 20                                   # 종료된 env 프로세스가 RAM을 반환할 시간
  chown -R 1000:1000 /workspace/Re_implementation
done
