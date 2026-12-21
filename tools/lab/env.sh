# . ~/strata-rd/bin/env.sh TREE
# Lab environment for a native strata-nemo run in build tree TREE
# (~/strata-rd/builds/NAME/src or any GCNStrata tree with serve/nemo):
#   $p      the production MC Fidelity GGUF (checked: exists, expected size)
#   NEMO_*  exactly the QUALIFIED set of TREE's own adapter (serve/nemo/__main__.py),
#           so a candidate always runs with its own qualified flags.
# NEMO_LOCK_EMBED is unset: lab processes have an 8 MiB memlock limit.
_tree=${1:?usage: . env.sh TREE}
p=/home/radneon/models-nvme/nemochonk-nano-95b-a7b-mc/NemoChonk-Nano-95B-A7B-Preview-MC-MXFP4-Q8_0.gguf
[ "$(stat -c %s "$p" 2>/dev/null)" = 55168915904 ] || { echo "env.sh: unexpected model at $p" >&2; return 1; }
for _v in $(env | grep -o '^NEMO_[A-Z0-9_]*'); do unset "$_v"; done
eval "$(python3 - "$_tree/serve/nemo/__main__.py" <<'PY'
import ast,re,sys
m=re.search(r'QUALIFIED = (\{.*?\n\})',open(sys.argv[1]).read(),re.S)
print(' '.join(f'export {k}={v};' for k,v in ast.literal_eval(m.group(1)).items()))
PY
)" || return 1
export p OPENBLAS_NUM_THREADS=1
unset NEMO_LOCK_EMBED _tree _v
