#!/bin/zsh
# preview.sh ep01 zh [场景,场景] : 低清、每秒一帧
cd "$(dirname "$0")/.."; d=film/frames/$1_$2_low
if [[ -n ${3:-} ]]; then for w in ${(s:,:)3}; do rm -rf $d/$w; done; else rm -rf $d; fi
film/render.sh $1 $2 640 12 30 ${3:-}
