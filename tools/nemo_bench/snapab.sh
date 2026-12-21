#!/bin/bash
# Under stratactl lab run only. OUT MODE SIZES TOKENS ROUNDS TREE[:FLAGS] ...
set -eo pipefail
: "${STRATA_PROGRESS:?lab run only}"
umask 077
R=$HOME/strata-rd
E=$R/exp/tb-snapshot
S=$E/evidence
[[ $1 =~ ^[[:alnum:]_-]+$ ]]
"$R/bin/labctl" df --need 10
out=$S/$1; mode=$2; sizes=$3; tokens=$4; rounds=$5; shift 5
mkdir "$out"
for ((r=1;r<=rounds;r++)); do
  i=0
  for arm in "$@"; do
    i=$((i+1))
    (
      cd "$R/builds/${arm%%:*}/src"
      . "$R/bin/env.sh" "$PWD"
      if [[ $arm == *:* ]]; then IFS=, read -ra flags <<< "${arm#*:}"; for flag in "${flags[@]}"; do [[ $flag == ?*=* ]]; export "$flag"; done; fi
      test "$(stat -c '%d:%i:%s:%Z' "$p")" = "$(cat "$S/model.stat")"
      export NEMO_STATE_TEST=1 NEMO_SNAP_MODEL=$(cat "$S/model.sha")
      export NEMO_SNAP_DIR=$E/scratch/cache
      mkdir -m700 -p "$NEMO_SNAP_DIR"
      export DEC_STDERR=$out/arm$i.eng
      /usr/bin/time -f '%e' -a -o "$out/wall" python3 -B "$PWD/tools/nemo_bench/snapdec.py" "$p" ./native/strata-nemo "a$i.r$r" "$sizes" "$tokens" "$mode" >> "$out/arm$i.jsonl" 2>> "$out/arm$i.err"
    )
  done
done
