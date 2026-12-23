#!/bin/zsh
# sheets.sh ep01 zh 每张秒数 步长 总秒数 [low] → /tmp/<ep>_<lang>_<k>.png
cd "$(dirname "$0")/.."; k=0; for ((a=0;a<$5;a+=$3)); do .venv-3d/bin/python film/compose.py sheet $1 $2 /tmp/$1_$2_$k.png 6 $a $((a+$3)) $4 ${6:-} & ((k++)); done; wait
