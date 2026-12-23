#!/bin/zsh
# render.sh ep01 zh [宽=1920] [采样=16] [步长=1] [场景,场景] : 6 个进程分摊，已有的帧跳过
cd "$(dirname "$0")/.."; mkdir -p logs; ep=$1; lang=$2; w=${3:-1920}; sm=${4:-16}; st=${5:-1}
P=.venv-3d/bin/python; $P film/run.py plan $ep $lang > logs/plan_${ep}_$lang.log 2>&1 || { tail -5 logs/plan_${ep}_$lang.log; exit 1; }
for k in 0 1 2 3 4 5; do $P film/run.py render $ep $lang $k 6 $w $sm $st ${6:-} > logs/render_${ep}_${lang}_$k.log 2>&1 & done; wait
grep -h -B2 -A14 "Traceback" logs/render_${ep}_${lang}_?.log | head -30
exit 0
