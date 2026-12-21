# Nemo lab decode snapshots

Use the updated `tools/lab/install` after integration. Build via `tools/lab/push-build`.
Use a private directory under your labctl experiment's **declared expendable scratch**.
Snapshots contain prompt IDs, logits and model state. Never publish or archive them.
Single writer only; no concurrent edits, mounts shared with untrusted users or symlinks.
Before the lease, create a receipt once for the immutable GGUF (includes tokenizer):

```bash
R=$HOME/strata-rd; E=$R/exp/tb-snapshot; C=$E/scratch/faults
. "$R/bin/env.sh" "$R/builds/tb-snap3/src"
"$R/bin/labctl" df --need 9
python3 -B "$R/bin/snapcache.py" "$C" "$p"
```

Run the following argv **only via `stratactl lab run`** with an idle lease and
controller heartbeats (`ops/lab-owner` on the controller). Substitute absolute
paths, use a fresh evidence directory, and allow for engine startup and the
longest cold miss between completed prompts. For example, two fresh processes:

```bash
/usr/bin/env APIMODE=1 DEC_SNAPSHOTS="$C" "$R/bin/ab-decode" \
  "$E/evidence/example" 0,8192,cap:0010,cap:0013 1024 2 tb-snap3
```

Without `DEC_SNAPSHOTS`, normal prefix planning is unchanged. For mandatory
cold qualification omit it and set `DEC2_ARGS=--cold`. Snapshot mode resets
each prompt. A miss computes the complete prompt in this process and tries to
save it. `prefill_mode=restored` has `computed=0`, null prefill rates/time,
separate lookup time; cold misses report save status/time. Compare `out_sha256`
and `verdict_sha256`, not only average acceptance. Never mix API and B3.

## Compatibility and resources

Only D8 text pipe3 under `NEMO_STATE_TEST=1` accepts `SW key ids` / `SL key ids`
(two lowercase SHA256 hex arguments) at completed command boundaries. The
private immutable file binds STATE_ABI, GGUF, arithmetic tag, ordered int32 IDs,
context, PP cuts, actual layer/cache strides and NEMO flags. Default arithmetic
tag is the ELF digest. For a reviewed compatible pair, set the same
`BUILD:NEMO_SNAP_ARITH=<64-hex>` on both arms. Never share across FP16/E4M3,
new weights, changed layout/arithmetic or untested state producers. Use independent
cold computation or first prove equivalent cold D/J (includes logits), draft
verdicts and continuation at relevant lengths. Bump ABI when interpretation
changes. Release and prefill performance checks must always run independently.

The snapshot includes all valid KV/index rows (MTP excludes BOS), committed
GDP and in-flight logical banks, sibling backup, residuals, previous hidden,
score ownership, policy and the six checkpoint records. Copy index and ranked
shortlist rebuild from tokens/device scores. XXH3 validates all parts before
mutation; not authentication. Transfer/allocation failure after validation kills
the engine, never resumes partially. Atomic publish via O_TMPFILE and rename.

File-backed mmap uses reclaimable page cache; cold disk reads can take seconds.
Default parallel pageable, `NEMO_SNAP_PIN=1` adds up to 32 MiB staging.
`SNAP_GIB=9` default LRU cap; reserve 80 GiB MemAvailable and 40 GiB disk
on write. Remove only your own cache when done. A daemon and incremental
file chains are unnecessary for this measured workload. `snapab.sh`/`snapdec.py`
are the original TB experiment-specific verification tools with separate keying;
`snapstress.py DIR` kills its own engine children and evicts files, so only use
an isolated, freshly prepared test directory inside a lab job.
