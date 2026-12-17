#!/bin/bash
# (컨테이너) v4 05b + 06 학습. 사용: bash train.sh <gpu> <suite> [<gpu> <suite> ...]
#   09_v4_train_eval.sh 버그 수정판: `a && cd && export && cmd1 & cmd2 &` 에서 cmd2/cmd3는 cd/export가 적용되지 않았음
source /opt/venv/openpi/bin/activate
cd /workspace/Re_implementation/Code
export REDFLOW_ROOT=/workspace/Re_implementation PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=/workspace/Re_implementation/Logs
while [ $# -ge 2 ]; do
  g=$1; s=$2; shift 2
  ( CUDA_VISIBLE_DEVICES=$g python 05b_base_tail.py --suite $s > $L/05b_v4_$s.log 2>&1 &&
    CUDA_VISIBLE_DEVICES=$g python train.py --suite $s --epochs 10 > $L/06_v4_$s.log 2>&1 ) &
done
wait
chown -R 1000:1000 /workspace/Re_implementation
