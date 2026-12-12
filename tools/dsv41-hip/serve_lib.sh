# serve_lib.sh: sourced by serve-rank0.sh, serve-rank1.sh and first_light.sh. Resolves serve.conf (or $TF_SERVE_CONF)
# for one rank on this box into SERVE_CMD (the argv) and SERVE_ENV (the whole environment the rank starts with:
# nothing else leaks in), checks the inputs, and writes the resolved form with identities (resolved.json).
# shellcheck shell=bash

SERVE_TOOLS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SERVE_CONF=${TF_SERVE_CONF:-$SERVE_TOOLS/serve.conf}

die() { echo "$(basename "$0"): $*" >&2; exit 1; }

# serve_load RANK: the config for RANK on this box (paths expanded with this box's $HOME and RANK).
serve_load() {
  RANK=$1
  [ -f "$SERVE_CONF" ] || die "no config $SERVE_CONF"
  # shellcheck source=serve.conf
  source "$SERVE_CONF"
  DEPLOY_DIR_RAW=$DEPLOY_DIR  # unexpanded: another box's own $HOME (first_light.sh names rank 0's tools with it)
  ROCM_PATH=${ROCM_PATH:-}   # optional alternate ROCm install root; empty: the system /opt/rocm
  local v
  # in this order: a path may name one expanded before it ($BUNDLE)
  for v in DEPLOY_DIR BUNDLE MODEL_DIR RANK_CACHE DS_KIT ENGRAM_DIR TOKEN_MAP RUN_ROOT ROCM_PATH; do eval "$v=\"${!v}\""; done
  [ -z "$ROCM_PATH" ] || [ -d "$ROCM_PATH/lib" ] || die "ROCM_PATH has no lib/: $ROCM_PATH"
  PROMPT_DISK_GIB=${PROMPT_DISK_GIB:-0}
  [ -n "${PROMPT_DISK_DIR:-}" ] && eval "PROMPT_DISK_DIR=\"$PROMPT_DISK_DIR\""
  # the image settings serve.conf describes and TEST_FAULT (TF_DS_TEST_FAULT, recovery tests); empty when not set
  VISION_DIR=${VISION_DIR:-} VISION_BIAS_SHA256=${VISION_BIAS_SHA256:-} TEST_FAULT=${TEST_FAULT:-} MAX_IMAGES=${MAX_IMAGES:-}
  [ -z "$MAX_IMAGES" ] || [[ $MAX_IMAGES =~ ^[1-9][0-9]*$ ]] || die "MAX_IMAGES must be an image count from 1 (empty: the server's 32), not $MAX_IMAGES"
  MAX_IMAGE_TOKENS=${MAX_IMAGE_TOKENS:-}
  [ -z "$MAX_IMAGE_TOKENS" ] ||
    { [[ $MAX_IMAGE_TOKENS =~ ^[1-9][0-9]{3,4}$ ]] && [ "$MAX_IMAGE_TOKENS" -ge 1024 ] && [ "$MAX_IMAGE_TOKENS" -le 65536 ]; } ||
    die "MAX_IMAGE_TOKENS must be an image token count from 1024 to 65536 (empty: the engine's 4096), not $MAX_IMAGE_TOKENS"
  [ -n "$VISION_DIR" ] && eval "VISION_DIR=\"$VISION_DIR\""
  EDIT=${EDIT:-} EDIT_SHA256=${EDIT_SHA256:-}
  [ -n "$EDIT" ] && eval "EDIT=\"$EDIT\""
  case $MODALITIES in text|text_image) ;; *) die "MODALITIES must be text or text_image, not $MODALITIES";; esac
  BIN=$DEPLOY_DIR/native-hip/bin
  KIT=$DEPLOY_DIR/$KIT_SUBDIR
  [ "$PARALLEL" -ge 1 ] && [ "$PARALLEL" -le "$STREAMS" ] || die "PARALLEL $PARALLEL must be 1 .. STREAMS ($STREAMS)"
  local f size rows=
  for f in rope-plain-cos rope-plain-sin rope-compressed-cos rope-compressed-sin; do
    size=$(stat -L -c %s "$DS_KIT/$f.f32" 2>/dev/null) || die "no RoPE table $DS_KIT/$f.f32 (DS_KIT)"
    [ -z "$rows" ] || [ $((size / 128)) -lt "$rows" ] && rows=$((size / 128))
  done
  # the engine reads a stream's most positions (CONTEXT), a round's 48 rows and one (model.zig rope_rows), 128 B a row
  [ "$CONTEXT" -le $((rows - 49)) ] || die "CONTEXT $CONTEXT is past the RoPE tables' $rows rows (at most $((rows - 49)))"
  # POOL: the streams' shared pool (unset: CONTEXT, one stream may take it all); above CONTEXT, several long streams
  # share it while each request stays within CONTEXT (rank 0 TF_DS_POOL, rank 1 --pool; both ranks --context CONTEXT)
  POOL=${POOL:-$CONTEXT}
  [[ $POOL =~ ^[0-9]+$ ]] && [ "$POOL" -ge "$CONTEXT" ] || die "POOL $POOL must be a position count of at least CONTEXT ($CONTEXT)"
  # the transport: tcp (COLL_KIND host or proxy) or rdma (rdma_proxy.zig; kind rdma, one QP per pair: no stripes)
  TRANSPORT=${TRANSPORT:-tcp} RDMA_DEV0=${RDMA_DEV0:-} RDMA_DEV1=${RDMA_DEV1:-} RDMA_IFNAME=${RDMA_IFNAME:-} RDMA_GID=${RDMA_GID:-3}
  case $TRANSPORT in
    tcp) ;;
    rdma)
      COLL_KIND=rdma
      [ -z "$TP_STRIPE" ] || die "TRANSPORT=rdma: TP_STRIPE must be empty (the rdma collective moves every gather over one QP)"
      [ "${COLL_PROXY_STRIPE_KIB:-0}" = 0 ] || die "TRANSPORT=rdma: COLL_PROXY_STRIPE_KIB must be empty or 0 (no second proxy thread)"
      if [ -n "$RDMA_DEV0$RDMA_DEV1" ]; then
        [ -n "$RDMA_DEV0" ] && [ -n "$RDMA_DEV1" ] || die "TRANSPORT=rdma: RDMA_DEV0 and RDMA_DEV1 come together (both or neither)"
      fi
      [[ $RDMA_GID =~ ^[0-9]+$ ]] && [ "$RDMA_GID" -le 255 ] || die "RDMA_GID must be a GID index 0..255, not $RDMA_GID";;
    *) die "TRANSPORT must be tcp or rdma, not $TRANSPORT";;
  esac
  case $COLL_KIND in host|proxy|rdma) ;; *) die "COLL_KIND must be host or proxy (over tcp), not $COLL_KIND";; esac
  [ "$GRAPHS" = 0 ] || [ "$COLL_KIND" = proxy ] || [ "$COLL_KIND" = rdma ] || die "GRAPHS=1 needs COLL_KIND=proxy or TRANSPORT=rdma (tcp_host is not capturable)"
  [ "$GRAPHS" = 0 ] || [ "$COLL_KIND" = host ] || [ $((ROUND_ROWS * 64640 * 4)) -le $((COLL_SLOT_KIB * 1024)) ] ||
    die "GRAPHS=1: the head gather at ROUND_ROWS=$ROUND_ROWS ($((ROUND_ROWS * 64640 * 4)) B) exceeds COLL_SLOT_KIB=$COLL_SLOT_KIB"
  COPY_WIDTH=${COPY_WIDTH:-}
  if [ -n "$COPY_WIDTH" ] && [ "$COPY_WIDTH" != 0 ]; then
    local cw_cap=$ROUND_ROWS; [ "$cw_cap" -gt 16 ] && cw_cap=16
    [[ $COPY_WIDTH =~ ^[0-9]+$ ]] && [ "$COPY_WIDTH" -ge 6 ] && [ "$COPY_WIDTH" -le "$cw_cap" ] ||
      die "COPY_WIDTH must be empty, 0, or 6..$cw_cap (<= min(ROUND_ROWS, 16)), not $COPY_WIDTH"
  fi
  # (a configuration written before these settings existed runs with them off)
  SPAWN_UNIT=${SPAWN_UNIT:-0}
  # the host waits: each rank's own (not in the handshake), so empty leaves the engine's default (prompt mwaitx, decode spin)
  case ${COLL_PROMPT_WAIT:-} in ""|mwaitx|block|spin) ;; *) die "COLL_PROMPT_WAIT must be empty, mwaitx, block or spin, not $COLL_PROMPT_WAIT";; esac
  case ${COLL_DECODE_WAIT:-} in ""|spin|mwaitx) ;; *) die "COLL_DECODE_WAIT must be empty, spin or mwaitx, not $COLL_DECODE_WAIT";; esac
  case $SPAWN_UNIT in 0|1) ;; *) die "SPAWN_UNIT must be 0 or 1, not $SPAWN_UNIT";; esac
  REPLAY_FLOOR=${REPLAY_FLOOR:-0} HC_SIDE=${HC_SIDE:-0} HC_INLINE=${HC_INLINE:-0} ENGRAM_AIO=${ENGRAM_AIO:-0} TOP_K_MAX=${TOP_K_MAX:-0} SEED_RANDOM=${SEED_RANDOM:-0}
  L2_PREFETCH=${L2_PREFETCH:-0} LOOP_GUARD=${LOOP_GUARD:-1} DRAFT_TEMPERATURE=${DRAFT_TEMPERATURE:-0} ATTN_SIDE=${ATTN_SIDE:-1}
  SHARED_OVERLAP=${SHARED_OVERLAP:-0}
  CUTIN_GROUP_MAX=${CUTIN_GROUP_MAX:-1}
  PROMPT_BATCH=${PROMPT_BATCH:-0}
  [[ $DRAFT_TEMPERATURE =~ ^[0-9]+(\.[0-9]+)?$ ]] && awk -v t="$DRAFT_TEMPERATURE" 'BEGIN { exit !(t <= 100) }' \
    || die "DRAFT_TEMPERATURE must be a number from 0 (off) to 100, not $DRAFT_TEMPERATURE"
  DRAFT_BYPASS_AT=${DRAFT_BYPASS_AT:-0}
  [[ $DRAFT_BYPASS_AT =~ ^(0|[2-8])$ ]] || die "DRAFT_BYPASS_AT must be 0 or 2..8"
  FILL_SLICE_MS=${FILL_SLICE_MS:-0}
  [[ $FILL_SLICE_MS =~ ^[0-9]{1,6}$ ]] || die "FILL_SLICE_MS must be a whole number of ms up to 999999 (0: whole prompt passes)"
  [[ ${QUEUE_MAX:-} =~ ^([0-9]{1,6}|off)?$ ]] || die "QUEUE_MAX must be empty, a whole number of requests up to 999999, or off"
  [[ ${QUEUE_MIB:-} =~ ^([0-9]{1,7}|off)?$ ]] || die "QUEUE_MIB must be empty, a whole number of MiB up to 9999999, or off"
  [[ ${QUEUE_RETRY_S:-} =~ ^[0-9]{0,4}$ ]] || die "QUEUE_RETRY_S must be empty or a whole number of seconds up to 9999"
  FILL_CUT_IN=${FILL_CUT_IN:-0}
  [[ $FILL_CUT_IN =~ ^[0-9]{1,7}$ ]] || die "FILL_CUT_IN must be a whole number of prompt tokens up to 9999999 (0: no cut-ins)"
  FILL_ROUNDS=${FILL_ROUNDS:-1}
  [[ $FILL_ROUNDS =~ ^([1-9]|[1-5][0-9]|6[0-4])$ ]] || die "FILL_ROUNDS must be a whole number of decode rounds from 1 to 64 (1: a round a slice)"
  FILL_CUT_IN=$((10#$FILL_CUT_IN)) FILL_SLICE_MS=$((10#$FILL_SLICE_MS)) FILL_ROUNDS=$((10#$FILL_ROUNDS))
  [ "$FILL_CUT_IN" = 0 ] || [ "$FILL_SLICE_MS" != 0 ] || die "FILL_CUT_IN needs FILL_SLICE_MS above 0: a request cuts in between a prompt's slices"
  [ "$FILL_ROUNDS" = 1 ] || [ "$FILL_SLICE_MS" != 0 ] || die "FILL_ROUNDS above 1 needs FILL_SLICE_MS above 0: rounds run between a prompt's slices"
  # the image keys (rank 0; unset, empty or 0: off, the engine and server as before; none enters the plan text)
  IMAGE_ROWS_CACHE_MIB=${IMAGE_ROWS_CACHE_MIB:-0} IMAGE_MEMO=${IMAGE_MEMO:-0} FILL_IMAGES=${FILL_IMAGES:-0} TOWER_SLICE_MS=${TOWER_SLICE_MS:-0}
  IMAGE_ROWS_BUDGET_MIB=${IMAGE_ROWS_BUDGET_MIB:-0}
  [[ $IMAGE_ROWS_CACHE_MIB =~ ^[0-9]{1,6}$ ]] || die "IMAGE_ROWS_CACHE_MIB must be a whole number of MiB up to 999999 (empty or 0: no rows cache), not $IMAGE_ROWS_CACHE_MIB"
  [[ $IMAGE_ROWS_BUDGET_MIB =~ ^[0-9]{1,6}$ ]] || die "IMAGE_ROWS_BUDGET_MIB must be a whole number of MiB up to 999999 (empty or 0: no budget), not $IMAGE_ROWS_BUDGET_MIB"
  [[ $IMAGE_MEMO =~ ^[0-9]{1,7}$ ]] || die "IMAGE_MEMO must be a whole number of pictures up to 9999999 (empty or 0: no memo), not $IMAGE_MEMO"
  [[ $TOWER_SLICE_MS =~ ^[0-9]{1,6}$ ]] || die "TOWER_SLICE_MS must be a whole number of ms up to 999999 (empty or 0: the tower runs free), not $TOWER_SLICE_MS"
  case $FILL_IMAGES in 0|1) ;; *) die "FILL_IMAGES must be 0 or 1 (empty: 0), not $FILL_IMAGES";; esac
  IMAGE_ROWS_CACHE_MIB=$((10#$IMAGE_ROWS_CACHE_MIB)) IMAGE_ROWS_BUDGET_MIB=$((10#$IMAGE_ROWS_BUDGET_MIB)) IMAGE_MEMO=$((10#$IMAGE_MEMO)) TOWER_SLICE_MS=$((10#$TOWER_SLICE_MS))
  [ "$FILL_IMAGES" = 0 ] || [ "$FILL_SLICE_MS" != 0 ] || die "FILL_IMAGES=1 needs FILL_SLICE_MS above 0: an image prompt reads in those slices"
  # the switch acts only on drafted TP2 shared rounds that can hold that many streams; elsewhere it is off
  if [ "$DRAFTS" != 1 ] || [ "$WORLD" != 2 ] || [ "$DRAFT_BYPASS_AT" -gt "$STREAMS" ]; then DRAFT_BYPASS_AT=0; fi
  for v in REPLAY_FLOOR HC_SIDE HC_INLINE ENGRAM_AIO SEED_RANDOM L2_PREFETCH LOOP_GUARD ATTN_SIDE SHARED_OVERLAP PROMPT_BATCH; do case ${!v} in 0|1) ;; *) die "$v must be 0 or 1, not ${!v}";; esac; done
  [[ $CUTIN_GROUP_MAX =~ ^[1-8]$ ]] || die "CUTIN_GROUP_MAX must be 1..8, not $CUTIN_GROUP_MAX"
  # the inline mixes leave no side work for HC_SIDE's stream (the engine refuses the pair too: Round.useSide)
  [ "$HC_INLINE" = 0 ] || [ "$HC_SIDE" = 0 ] || die "HC_INLINE=1 leaves the mixes no side work: HC_SIDE must be 0"
  COLL_DTYPE=${COLL_DTYPE:-}
  case "$COLL_DTYPE" in ""|f32|bf16) ;; *) die "COLL_DTYPE must be empty, f32, or bf16, not $COLL_DTYPE";; esac
  HEAD_ARGMAX=${HEAD_ARGMAX:-}
  case "$HEAD_ARGMAX" in ""|0|1|check) ;; *) die "HEAD_ARGMAX must be empty, 0, 1, or check, not $HEAD_ARGMAX";; esac
  EXPERTS_FUSED=${EXPERTS_FUSED:-} EXPERT_STRIPS=${EXPERT_STRIPS:-} LOAD_RING=${LOAD_RING:-}
  case "$EXPERTS_FUSED" in ""|0|1) ;; *) die "EXPERTS_FUSED must be empty, 0, or 1, not $EXPERTS_FUSED";; esac
  case "$EXPERT_STRIPS" in ""|0|1) ;; *) die "EXPERT_STRIPS must be empty, 0, or 1, not $EXPERT_STRIPS";; esac
  case "$LOAD_RING" in ""|0|1) ;; *) die "LOAD_RING must be empty, 0, or 1, not $LOAD_RING";; esac
  # the L2 prefetch's touch flavour and grid (TF_DS_L2_PREFETCH_MODE / _BLOCKS; empty: the engine's defaults)
  L2_PREFETCH_MODE=${L2_PREFETCH_MODE:-} L2_PREFETCH_BLOCKS=${L2_PREFETCH_BLOCKS:-}
  case "$L2_PREFETCH_MODE" in
    ""|plain|dlc|line|line_dlc|line256|line256_dlc|slc|glc_slc|glc|nt) ;;
    *) die "L2_PREFETCH_MODE must be empty or plain, dlc, line, line_dlc, line256, line256_dlc, slc, glc_slc, glc, nt, not $L2_PREFETCH_MODE";;
  esac
  [[ $L2_PREFETCH_BLOCKS =~ ^([1-9]|[1-5][0-9]|6[0-4])?$ ]] ||
    die "L2_PREFETCH_BLOCKS must be empty or 1..64, not $L2_PREFETCH_BLOCKS"
  [[ $TOP_K_MAX =~ ^[0-9]+$ ]] || die "TOP_K_MAX must be a whole number (0: off), not $TOP_K_MAX"
  ENGRAM_ROW_CACHE_MIB=${ENGRAM_ROW_CACHE_MIB:-0}
  [[ $ENGRAM_ROW_CACHE_MIB =~ ^[0-9]+$ ]] && [ "$ENGRAM_ROW_CACHE_MIB" -le 65536 ] ||
    die "ENGRAM_ROW_CACHE_MIB must be a whole number of MiB up to 65536 (empty or 0: none), not $ENGRAM_ROW_CACHE_MIB"
  # the SSE keepalive (rank 0; unset, empty or 0: off, the server as before)
  [ -z "${SSE_KEEPALIVE:-}" ] || [[ $SSE_KEEPALIVE =~ ^[0-9]+$ ]] ||
    die "SSE_KEEPALIVE must be a whole number of seconds (0 or empty: off), not $SSE_KEEPALIVE"
  # sf-disk (off unless PROMPT_DISK_GIB > 0): it writes what the memory tier keeps, so that must be on
  [[ $PROMPT_DISK_GIB =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "PROMPT_DISK_GIB must be a number of GiB (0: off), not $PROMPT_DISK_GIB"
  if serve_disk_on; then
    awk -v g="${PROMPT_CACHE_GIB:-0}" 'BEGIN { exit !(g > 0) }' || die "PROMPT_DISK_GIB=$PROMPT_DISK_GIB needs PROMPT_CACHE_GIB > 0 (the disk tier writes the kept states)"
    [ "$WORLD" = 2 ] || die "PROMPT_DISK_GIB: the disk tier runs on the TP2 pair (WORLD=2)"
    local k
    for k in PROMPT_DISK_FLOOR_GIB PROMPT_DISK_QUEUE_MIB PROMPT_DISK_MIN_TOKENS PROMPT_DISK_RATE_MIB; do
      [ -z "${!k:-}" ] || [[ ${!k} =~ ^[0-9]+$ ]] || die "$k must be a whole number, not ${!k}"
    done
  fi
}

# serve_disk_on: true when the configuration turns sf-disk on (PROMPT_DISK_GIB > 0).
serve_disk_on() { awk -v g="${PROMPT_DISK_GIB:-0}" 'BEGIN { exit !(g > 0) }'; }

# serve_check: every input this rank reads is here (paths only; verify_inputs.sh checks the bytes).
serve_check() {
  local f
  for f in "$MODEL_DIR/config.json" "$MODEL_DIR/tokenizer.json" "$MODEL_DIR/chat_template.jinja" "$RANK_CACHE" "$DS_KIT/engram.json" "$ENGRAM_DIR" "$TOKEN_MAP" "$KIT/manifest.json" \
           "$BIN/tensorfold-native" "$BIN/tf-dsv41-lanes" "$BUNDLE/inputs_manifest.json" "$DEPLOY_DIR/DEPLOY.json"; do
    [ -e "$f" ] || die "rank $RANK: missing $f"
  done
  local sum
  if [ "$MODALITIES" = text_image ]; then
    local bias=$DS_KIT/vision/gate_bias_vl.safetensors
    [ -f "$bias" ] || die "rank $RANK: MODALITIES=text_image needs $bias (tools/dsv41-zig/kit/make_bias_vl.py; deploy_rank0.sh --ds-kit copies it)"
    [ -n "$VISION_BIAS_SHA256" ] || die "rank $RANK: MODALITIES=text_image needs VISION_BIAS_SHA256 (the routing biases' sha256)"
    sum=$(sha256sum "$bias" | cut -d' ' -f1)
    [ "$sum" = "$VISION_BIAS_SHA256" ] || die "rank $RANK: $bias is $sum, the config pins $VISION_BIAS_SHA256"
    if [ "$RANK" = 0 ]; then
      [ -n "$VISION_DIR" ] && [ -f "$VISION_DIR/SHA256SUMS" ] || die "rank 0: MODALITIES=text_image needs VISION_DIR, the tower's sidecar with its SHA256SUMS (tools/dsv41-zig/kit/make_vision_sidecar.py); now '$VISION_DIR'"
      (cd "$VISION_DIR" && sha256sum --quiet -c SHA256SUMS) >&2 || die "rank 0: the vision sidecar $VISION_DIR does not match its SHA256SUMS"
    fi
  fi
  if [ -n "$EDIT" ]; then
    [ -f "$EDIT" ] || die "rank $RANK: missing the edit $EDIT (tools/dsv41-hip/make_edit.py)"
    [ -n "$EDIT_SHA256" ] || die "rank $RANK: EDIT needs EDIT_SHA256 (the edit file's sha256, which make_edit.py prints)"
    sum=$(sha256sum "$EDIT" | cut -d' ' -f1)
    [ "$sum" = "$EDIT_SHA256" ] || die "rank $RANK: $EDIT is $sum, the config pins $EDIT_SHA256"
    # the pack the edit was made from (its metadata's base, REPO@COMMIT) is the bundle's checkpoint
    python3 - "$EDIT" "$BUNDLE/inputs_manifest.json" <<'PY' || die "rank $RANK: $EDIT was made for another pack than $BUNDLE's"
import json, struct, sys
with open(sys.argv[1], "rb") as f:
    meta = json.loads(f.read(struct.unpack("<Q", f.read(8))[0])).get("__metadata__") or {}
dc = json.load(open(sys.argv[2])).get("declared_checkpoint") or {}
repo, _, rev = str(meta.get("base", "")).partition("@")
sys.exit(0 if (repo, rev) == (dc.get("repository"), dc.get("revision")) else 1)
PY
  fi
  sum=$(sha256sum "$BUNDLE/inputs_manifest.json" | cut -d' ' -f1)
  [ "$sum" = "$BUNDLE_SHA256" ] || die "rank $RANK: inputs_manifest.json is $sum, the config pins $BUNDLE_SHA256"
  # U16: RANK_CACHE holds exactly the cache file the manifest names for this rank (the engine takes any
  # rank<R>of<W>-*.bin, so a stale or substituted cache under another key is refused here), and with VERIFY_REPORT=1
  # this box's verify_inputs.sh report (BUNDLE.verify-rank<R>-<host>.json) passed for this manifest
  python3 - "$BUNDLE/inputs_manifest.json" "$RANK_CACHE" "$RANK" "$WORLD" "${VERIFY_REPORT:-1}" \
    "$BUNDLE.verify-rank$RANK-$(hostname).json" "$BUNDLE_SHA256" <<'PY' || die "rank $RANK: the inputs are not the verified bundle's"
import json, os, sys
manifest, cache, rank, world, need_report, report, sha = sys.argv[1:8]
want = [c["build"]["report"]["file"] for c in json.load(open(manifest))["rank_caches"] if c["rank"] == int(rank)]
have = sorted(n for n in os.listdir(cache) if n.startswith(f"rank{rank}of{world}-") and n.endswith(".bin"))
if len(want) != 1 or have != want:
    sys.exit(f"rank cache {cache} holds {have or 'no cache'}, the manifest names {want}")
if need_report == "1":
    if not os.path.exists(report):
        sys.exit(f"no verify report {report} (tools/dsv41-hip/verify_inputs.sh)")
    r = json.load(open(report))
    if r.get("status") != "pass" or r.get("rank") != int(rank) or r.get("manifest_sha256") != sha:
        sys.exit(f"verify report {report}: status {r.get('status')}, rank {r.get('rank')}, manifest "
                 f"{r.get('manifest_sha256', 'not recorded')}; wanted pass for rank {rank} and manifest {sha}")
PY
  [ "$TRANSPORT" = rdma ] && serve_rdma_check
  return 0
}

# serve_rdma_check (TRANSPORT=rdma): this rank's device, port, GID, memlock and uverbs (rdma_check.py). The slab the
# proxy registers is 2 x 8 slots x COLL_SLOT_KIB (the engine's TF_COLL_SLOTS default); memlock must hold at least
# that, and 256 MiB.
serve_rdma_check() {
  local dv=RDMA_DEV$RANK need args=()
  need=$(( (2 * 8 * COLL_SLOT_KIB + 1023) / 1024 ))
  [ "$need" -ge 256 ] || need=256
  [ -n "${!dv:-}" ] && args+=(--dev "${!dv}")
  [ -n "$RDMA_IFNAME" ] && args+=(--ifname "$RDMA_IFNAME")
  python3 "$SERVE_TOOLS/rdma_check.py" "${args[@]}" --gid "$RDMA_GID" --memlock-mib "$need" >&2 ||
    die "rank $RANK: the rdma check failed on $(hostname) (rdma_check.py above)"
}

# serve_idle (U25): this box is idle before a rank starts: no other engine process, and MemAvailable at least the
# rank's peak (PEAK_GIB) plus 8 GiB.
serve_idle() {
  local others avail
  others=$(pgrep -x -d, 'ds4|ds4-server|ds4-bench|tensorfold-nati|tf-dsv41-lanes|tf-dsv41-layer' || true)
  [ -z "$others" ] || die "rank $RANK: $(hostname) is not idle: engine process(es) $others"
  avail=$(awk '/^MemAvailable:/ { print int($2 / 1048576) }' /proc/meminfo)
  [ "$avail" -ge $((PEAK_GIB + 8)) ] || die "rank $RANK: MemAvailable ${avail} GiB on $(hostname), a rank needs ${PEAK_GIB} + 8 GiB"
}

# serve_env: SERVE_ENV, the rank's whole environment (env -i starts it with exactly this).
serve_env() {
  SERVE_ENV=(HOME="$HOME" USER="${USER:-}" PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8
    TF_GPU_STRICT="$GPU_STRICT" TF_HIP_DEVICE="$HIP_DEVICE" TENSORFOLD_HIP_MEMORY_LIMIT_GB="$MEMORY_LIMIT_GB"
    TF_DS_MODALITIES="$MODALITIES" TF_DS_GRAPHS="$GRAPHS" TF_DS_ARENA_GIB="$ARENA_GIB"
    TF_COLL_STRIPE_MIB="$COLL_STRIPE_MIB" TF_COLL_RTO_MIN_US="$COLL_RTO_MIN_US" TF_COLL_PROGRESS_MS="$COLL_PROGRESS_MS"
    TF_COLL_STAGING="$COLL_STAGING" TF_COLL_KIND="$COLL_KIND" ${AUX:+"TF_DS_AUX=$AUX"} TF_DS_REPLAY_FLOOR="$REPLAY_FLOOR")
  # TF_DS_AUX only when AUX is set: unset is hip (tri_aux.Which.fromEnv), and an empty value is BadSetting at load
  # the proxy settings serve both slot collectives (tcp_proxy and rdma_proxy); the stripe thread is tcp_proxy's only
  case $COLL_KIND in proxy|rdma) SERVE_ENV+=(TF_COLL_PROXY_CPU="$COLL_PROXY_CPU" TF_COLL_SLOT_KIB="$COLL_SLOT_KIB");; esac
  [ "$COLL_KIND" = proxy ] && SERVE_ENV+=(TF_COLL_PROXY_STRIPE_KIB="${COLL_PROXY_STRIPE_KIB:-0}" TF_COLL_PROXY_CPU2="${COLL_PROXY_CPU2:-7}")
  if [ "$TRANSPORT" = rdma ]; then
    SERVE_ENV+=(TF_RDMA_GID_INDEX="$RDMA_GID")
    [ -n "$RDMA_DEV0" ] && SERVE_ENV+=(TF_RDMA_DEVICES="$RDMA_DEV0,$RDMA_DEV1")   # rank order: rank 0's, rank 1's
    [ -n "$RDMA_IFNAME" ] && SERVE_ENV+=(TF_RDMA_IFNAME="$RDMA_IFNAME")
  fi
  [ -n "${COLL_GPU_WAIT_S:-}" ] && SERVE_ENV+=(TF_COLL_GPU_WAIT_S="$COLL_GPU_WAIT_S")  # (a conf without them: the engine's)
  [ -n "${MEMORY_RESERVE_GIB:-}" ] && SERVE_ENV+=(TENSORFOLD_MEMORY_RESERVE_GIB="$MEMORY_RESERVE_GIB")
  [ -n "${COLL_GPU_WARN_S:-}" ] && SERVE_ENV+=(TF_COLL_GPU_WARN_S="$COLL_GPU_WARN_S")
  [ -n "${COLL_PROMPT_WAIT:-}" ] && SERVE_ENV+=(TF_COLL_PROMPT_WAIT="$COLL_PROMPT_WAIT")
  [ -n "${COLL_DECODE_WAIT:-}" ] && SERVE_ENV+=(TF_COLL_DECODE_WAIT="$COLL_DECODE_WAIT")
  # rank 0's Pillow child runs python3 -I, which ignores PYTHONPATH: a Pillow the box lacks comes by TF_PIL_PATH
  [ -n "${PIL_PATH:-}" ] && [ "$MODALITIES" = text_image ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_PIL_PATH="$PIL_PATH")
  # COLL_TIME (1 or sync; empty: off): TF_DS_COLL_TIME, rank 0's collective time by kind on its lanes lines
  [ -n "${COLL_TIME:-}" ] && SERVE_ENV+=(TF_DS_COLL_TIME="$COLL_TIME")
  [ -n "$TP_DATA_PORT" ] && SERVE_ENV+=(TF_TP_DATA_PORT="$TP_DATA_PORT")
  [ -n "$TP_STRIPE" ] && SERVE_ENV+=(TF_TP_STRIPE="$TP_STRIPE")
  [ -n "${ROUND_MS:-}" ] && SERVE_ENV+=(TF_DS_ROUND_MS="$ROUND_MS")
  [ -n "${DRAFT_MS:-}" ] && SERVE_ENV+=(TF_DS_DRAFT_MS="$DRAFT_MS")
  [ -n "${COPY_WIDTH:-}" ] && [ "$COPY_WIDTH" != 0 ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_DS_COPY_WIDTH="$COPY_WIDTH")
  [ -n "${FIX_K:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_DS_FIX_K="$FIX_K")
  [ -n "${FROZEN_TIMING:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_LANES_FROZEN_TIMING="$FROZEN_TIMING")
  [ "$RANK" = 0 ] && SERVE_ENV+=(TF_DS_DRAFT_BYPASS_AT="$DRAFT_BYPASS_AT")
  [ "$RANK" = 0 ] && SERVE_ENV+=(TF_FILL_SLICE_MS="$FILL_SLICE_MS")
  [ "$RANK" = 0 ] && SERVE_ENV+=(TF_FILL_ROUNDS="$FILL_ROUNDS")
  [ -n "${QUEUE_MAX:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_QUEUE_MAX="$QUEUE_MAX")
  [ -n "${QUEUE_MIB:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_QUEUE_MIB="$QUEUE_MIB")
  [ -n "${QUEUE_RETRY_S:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_QUEUE_RETRY_S="$QUEUE_RETRY_S")
  [ "$RANK" = 0 ] && [ "$FILL_CUT_IN" != 0 ] && SERVE_ENV+=(TF_FILL_CUT_IN="$FILL_CUT_IN")
  [ "$RANK" = 0 ] && SERVE_ENV+=(TF_CUTIN_GROUP_MAX="$CUTIN_GROUP_MAX")
  [ -n "${PROMPT_BATCH:-}" ] && SERVE_ENV+=(TF_DS_PROMPT_BATCH="$PROMPT_BATCH")
  # the image keys, rank 0 only and only when on (rank 1's behaviour does not depend on them; --vision-image-memo: serve_cmd)
  [ "$RANK" = 0 ] && [ "$FILL_IMAGES" != 0 ] && SERVE_ENV+=(TF_DS_FILL_IMAGES="$FILL_IMAGES")
  [ "$RANK" = 0 ] && [ "$IMAGE_ROWS_CACHE_MIB" != 0 ] && SERVE_ENV+=(TF_DS_IMAGE_ROWS_CACHE_MIB="$IMAGE_ROWS_CACHE_MIB")
  [ "$RANK" = 0 ] && [ "$IMAGE_ROWS_BUDGET_MIB" != 0 ] && SERVE_ENV+=(TF_DS_IMAGE_ROWS_BUDGET_MIB="$IMAGE_ROWS_BUDGET_MIB")
  [ "$RANK" = 0 ] && [ "$TOWER_SLICE_MS" != 0 ] && SERVE_ENV+=(TF_DS_TOWER_SLICE_MS="$TOWER_SLICE_MS")
  [ -n "${TRACE_ROUNDS:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_DS_TRACE_ROUNDS="$TRACE_ROUNDS")
  [ -n "${ROUND_LOGITS_SHA:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_DS_ROUND_LOGITS_SHA="$ROUND_LOGITS_SHA")
  [ -n "${GRAPHS_EAGER:-}" ] && SERVE_ENV+=(TF_DS_GRAPHS_EAGER="$GRAPHS_EAGER")
  # forked graph branches (L2_PREFETCH, HC_SIDE, ATTN_SIDE) overlap the main stream only with HIP's segment scheduling
  if [ "$L2_PREFETCH" = 1 ] || [ "$HC_SIDE" = 1 ] || [ "$ATTN_SIDE" = 1 ] || [ "$SHARED_OVERLAP" = 1 ]; then SERVE_ENV+=(DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=1); fi
  # the split doubles Chunk's cap-independent buffers (+474 MB at 16K, +0.62-0.68 GiB per rank at 63,488): serve.conf keeps it on (PREFILL_SPLIT_LARGE=1); LARGE=0 clears it above 16384
  if [ -n "${PREFILL_SPLIT:-}" ] && [ "$PREFILL_SPLIT" != 0 ] && [ "$CONTEXT" -gt 16384 ] && [ "${PREFILL_SPLIT_LARGE:-0}" != 1 ]; then
    echo "serve_lib: PREFILL_SPLIT off at CONTEXT $CONTEXT (> 16384, arena cost unmeasured; PREFILL_SPLIT_LARGE=1 keeps it)" >&2
    PREFILL_SPLIT=
  fi
  [ -n "${PREFILL_SPLIT:-}" ] && SERVE_ENV+=(TF_DS_PREFILL_SPLIT="$PREFILL_SPLIT")
  [ -n "${PREFILL_SPLIT_ZIP:-}" ] && SERVE_ENV+=(TF_DS_PREFILL_SPLIT_ZIP="$PREFILL_SPLIT_ZIP")
  [ -n "${PREFILL_CHUNK_ROWS:-}" ] && SERVE_ENV+=(TF_DS_PREFILL_CHUNK_ROWS="$PREFILL_CHUNK_ROWS")
  # An alternate ROCm runtime (e.g. 10.1 on a box that has it side by side); empty keeps the system /opt/rocm.
  [ -n "$ROCM_PATH" ] && SERVE_ENV+=(LD_LIBRARY_PATH="$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ROCM_PATH="$ROCM_PATH" HIP_PATH="$ROCM_PATH")
  [ -n "${COLL_DTYPE:-}" ] && [ "$COLL_DTYPE" != f32 ] && SERVE_ENV+=(TF_DS_COLL_DTYPE="$COLL_DTYPE")
  [ -n "${HEAD_ARGMAX:-}" ] && SERVE_ENV+=(TF_DS_HEAD_ARGMAX="$HEAD_ARGMAX")
  [ -n "${EXPERTS_FUSED:-}" ] && SERVE_ENV+=(TF_DS_EXPERTS_FUSED="$EXPERTS_FUSED")
  [ -n "${EXPERT_STRIPS:-}" ] && SERVE_ENV+=(TF_DS_EXPERT_STRIPS="$EXPERT_STRIPS")
  [ -n "${LOAD_RING:-}" ] && SERVE_ENV+=(TF_DS_LOAD_RING="$LOAD_RING")
  # rank-local, cache state only (the engine reads them in Round.usePrefetch): both ranks' own prefetch streams
  [ -n "${L2_PREFETCH_MODE:-}" ] && SERVE_ENV+=(TF_DS_L2_PREFETCH_MODE="$L2_PREFETCH_MODE")
  [ -n "${L2_PREFETCH_BLOCKS:-}" ] && SERVE_ENV+=(TF_DS_L2_PREFETCH_BLOCKS="$L2_PREFETCH_BLOCKS")
  [ -n "${COPY_CORPUS:-}" ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TENSORFOLD_COPY_CORPUS="$COPY_CORPUS")
  [ -n "${LOGITS_SHA:-}" ] && SERVE_ENV+=(TF_DS_LOGITS_SHA="$LOGITS_SHA")
  [ -n "${WINDOW_LOGITS:-}" ] && SERVE_ENV+=(TF_DS_WINDOW_LOGITS="$WINDOW_LOGITS")
  # the inline mixes, both ranks alike (the handshake's plan says hc_inline=1); nothing at all when off
  if [ "$HC_INLINE" = 1 ]; then SERVE_ENV+=(TF_DS_HC_INLINE=1); fi
  # the Engram row cache, each rank its own (not in the handshake: the rows are the tables' bytes); nothing when off
  if [ "${ENGRAM_ROW_CACHE_MIB:-0}" -gt 0 ]; then SERVE_ENV+=(TF_DS_ENGRAM_ROW_CACHE_MIB="$ENGRAM_ROW_CACHE_MIB"); fi
  # sf-disk, both ranks alike (the handshake compares " disk=1"); nothing at all when off
  if serve_disk_on; then
    mkdir -p "${PROMPT_DISK_DIR:-$HOME/strixfold-cache/prefix}" && chmod 700 "${PROMPT_DISK_DIR:-$HOME/strixfold-cache/prefix}" ||
      die "rank $RANK: cannot make PROMPT_DISK_DIR ${PROMPT_DISK_DIR:-$HOME/strixfold-cache/prefix}"
    SERVE_ENV+=(TF_DS_PROMPT_DISK_GIB="$PROMPT_DISK_GIB" TF_DS_PROMPT_DISK_DIR="${PROMPT_DISK_DIR:-$HOME/strixfold-cache/prefix}")
    [ -n "${PROMPT_DISK_FLOOR_GIB:-}" ] && SERVE_ENV+=(TF_DS_PROMPT_DISK_FLOOR_GIB="$PROMPT_DISK_FLOOR_GIB")
    [ -n "${PROMPT_DISK_QUEUE_MIB:-}" ] && SERVE_ENV+=(TF_DS_PROMPT_DISK_QUEUE_MIB="$PROMPT_DISK_QUEUE_MIB")
    [ -n "${PROMPT_DISK_MIN_TOKENS:-}" ] && SERVE_ENV+=(TF_DS_PROMPT_DISK_MIN_TOKENS="$PROMPT_DISK_MIN_TOKENS")
    [ -n "${PROMPT_DISK_RATE_MIB:-}" ] && SERVE_ENV+=(TF_DS_PROMPT_DISK_RATE_MIB="$PROMPT_DISK_RATE_MIB")
  fi
  [ "$MODALITIES" = text_image ] && [ "$RANK" = 0 ] && SERVE_ENV+=(TF_DS_VISION_DIR="$VISION_DIR")
  # a request's image tokens at most (rank 1: --image-tokens, serve_lanes_cmd); empty: the engine's 4096
  [ "$MODALITIES" = text_image ] && [ "$RANK" = 0 ] && [ -n "$MAX_IMAGE_TOKENS" ] && SERVE_ENV+=(TF_DS_IMAGE_TOKENS="$MAX_IMAGE_TOKENS")
  [ -n "$TEST_FAULT" ] && SERVE_ENV+=(TF_DS_TEST_FAULT="$TEST_FAULT")
  [ -n "$EDIT" ] && SERVE_ENV+=(TF_DS_EDIT="$EDIT")
  # the launch's identity in the peers' handshake (U46): the deployed commit, the bundle's and serve.conf's hashes
  local commit
  commit=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["commit"])' "$DEPLOY_DIR/DEPLOY.json")
  SERVE_ENV+=(TF_DS_DEPLOY="$commit" TF_DS_BUNDLE="$BUNDLE_SHA256" TF_DS_CONF="$(sha256sum "$SERVE_CONF" | cut -d' ' -f1)")
  # rank 1's run dir, where first_light.sh down leaves its stop marker (exit 0 on a stop, 1 on a lost peer)
  [ "$RANK" = 1 ] && [ -n "${RUN:-}" ] && SERVE_ENV+=(TF_TFP_RUN="$RUN")
  if [ "$RANK" = 0 ]; then
    SERVE_ENV+=(TF_TP_WORLD="$WORLD" TF_TP_MASTER="$MASTER_IP" TF_TP_PORT="$TP_PORT" TF_DS_RANK_CACHE="$RANK_CACHE"
      TF_DS_KIT="$DS_KIT" TF_DS_ENGRAM="$ENGRAM_DIR" TF_DS_TOKEN_MAP="$TOKEN_MAP" TF_DS_STREAMS="$STREAMS"
      TF_DS_ROUND_ROWS="$ROUND_ROWS" TENSORFOLD_HIP_KERNELS="$KIT" TF_DS_HC_SIDE="$HC_SIDE" TF_DS_ENGRAM_AIO="$ENGRAM_AIO"
      TF_TOP_K_MAX="$TOP_K_MAX" TF_SEED_RANDOM="$SEED_RANDOM" TF_DS_L2_PREFETCH="$L2_PREFETCH" TF_DS_POOL="$POOL"
      TF_DS_ATTN_SIDE="$ATTN_SIDE" TF_DS_SHARED_OVERLAP="$SHARED_OVERLAP" TF_DS_PROMPT_BATCH="$PROMPT_BATCH")
    if [ -n "${SSE_KEEPALIVE:-}" ] && [ "$SSE_KEEPALIVE" != 0 ]; then
      SERVE_ENV+=(TENSORFOLD_SSE_KEEPALIVE="$SSE_KEEPALIVE")
    fi
  fi
}

# serve_lanes_cmd: SERVE_CMD, tf-dsv41-lanes for this rank with the configuration's engine settings (rank 1's serving
# command; with rank 0 and --requests, the lane gate of the same configuration: qual/lane_gate.sh).
serve_lanes_cmd() {
  SERVE_CMD=("$BIN/tf-dsv41-lanes" "$MODEL_DIR" "$RANK_CACHE" "$RANK" "$WORLD" "$MASTER_IP" "$TP_PORT" "$DS_KIT"
    --pool "$POOL" --context "$CONTEXT" --streams "$STREAMS" --round-rows "$ROUND_ROWS" --drafts "$DRAFTS"
    --engram "$ENGRAM_DIR" --token-map "$TOKEN_MAP" --modalities "$MODALITIES" --hip-kit "$KIT"
    --arena-gib "$ARENA_GIB" --graphs "$GRAPHS" --side "$HC_SIDE" --aio "$ENGRAM_AIO" --prefetch "$L2_PREFETCH"
    --attn-side "$ATTN_SIDE")
  [ -n "$ROUND_MS" ] && SERVE_CMD+=(--round-ms "$ROUND_MS")
  [ -n "$DRAFT_MS" ] && SERVE_CMD+=(--draft-ms "$DRAFT_MS")
  if [ "$MODALITIES" = text_image ] && [ -n "$MAX_IMAGE_TOKENS" ]; then SERVE_CMD+=(--image-tokens "$MAX_IMAGE_TOKENS"); fi
  return 0
}

# serve_cmd: SERVE_CMD, the rank's argv. Rank 1's --pool, --context, --streams, --round-rows and --graphs are rank 0's
# TF_DS_POOL, --context, TF_DS_STREAMS, TF_DS_ROUND_ROWS and TF_DS_GRAPHS (upstream #25), from the same variables
# (tf-dsv41-lanes reads --graphs, --side, --aio, --prefetch and --attn-side, not TF_DS_GRAPHS, TF_DS_HC_SIDE,
# TF_DS_ENGRAM_AIO, TF_DS_L2_PREFETCH and TF_DS_ATTN_SIDE); rank 1's --image-tokens is rank 0's TF_DS_IMAGE_TOKENS (MAX_IMAGE_TOKENS, text_image only).
serve_cmd() {
  if [ "$RANK" = 0 ]; then
    SERVE_CMD=("$BIN/tensorfold-native" serve "$MODEL_DIR" --host "$SERVE_HOST" --port "$SERVE_PORT" --name "$SERVE_NAME"
      --context "$CONTEXT" --parallel "$PARALLEL" --max-tokens "$MAX_TOKENS" --temperature "$TEMPERATURE"
      --prompt-cache-gib "$PROMPT_CACHE_GIB" --no-update-check)
    [ "$THINKING" = 1 ] && SERVE_CMD+=(--thinking) || SERVE_CMD+=(--no-thinking)
    [ "$LOOP_GUARD" = 1 ] && SERVE_CMD+=(--loop-guard)
    # (0: the flag is left out, the argv of a build without it)
    awk -v t="$DRAFT_TEMPERATURE" 'BEGIN { exit !(t > 0) }' && SERVE_CMD+=(--draft-temperature "$DRAFT_TEMPERATURE")
    [ "$DRAFTS" = 1 ] || SERVE_CMD+=(--no-drafts)
    # (empty: the flag is left out, the server's default)
    [ -z "$MAX_IMAGES" ] || SERVE_CMD+=(--vision-max-images "$MAX_IMAGES")
    # (0: the flag is left out, the argv of a build without it)
    [ "$IMAGE_MEMO" = 0 ] || SERVE_CMD+=(--vision-image-memo "$IMAGE_MEMO")
  else
    serve_lanes_cmd
    [ -n "${LOGITS_SHA:-}" ] && SERVE_CMD+=(--logits-sha "$LOGITS_SHA")
  fi
  return 0
}

# serve_resolved FILE: the resolved configuration and this box's identities (what ran, from which bytes).
serve_resolved() {
  python3 - "$1" "$RANK" "$(hostname)" "$SERVE_CONF" "$DEPLOY_DIR" "$KIT" "$RANK_CACHE" "${SERVE_CMD[@]}" -- "${SERVE_ENV[@]}" <<'PY'
import hashlib, json, os, sys, time
out, rank, host, conf, deploy, kit, cache = sys.argv[1:8]
rest = sys.argv[8:]
cut = rest.index("--")
cmd, env = rest[:cut], rest[cut + 1:]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
dep = json.load(open(os.path.join(deploy, "DEPLOY.json")))
caches = sorted(n for n in os.listdir(cache) if n.startswith(f"rank{rank}of"))
json.dump({
    "schema": "tf-port-serve/1", "rank": int(rank), "host": host, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "config": conf, "config_sha256": sha(conf), "deploy": {"dir": os.path.realpath(deploy), "commit": dep.get("commit"), "tree": dep.get("tree")},
    "binary_sha256": sha(cmd[0]), "kit_manifest_sha256": sha(os.path.join(kit, "manifest.json")), "rank_cache_files": caches,
    "argv": cmd, "env": dict(e.split("=", 1) for e in env),
}, open(out, "w"), indent=1)
PY
}

# serve_unit NAME DIR: the transient user unit's name for a run's process (SPAWN_UNIT=1): tfp-NAME-<run id>.
serve_unit() { echo "tfp-$1-$(basename "$2" | tr -dc '0-9A-Za-z' | tail -c 24)"; }

# serve_unit_start UNIT LOG CMD...: CMD as the transient user unit UNIT (its output appended to LOG, cwd the log's
# directory), outside the caller's session: logind's KillUserProcesses=yes ends a session's processes with the session,
# a unit under the user manager stays. The unit's main process is CMD; nothing stops it but the caller (serve_stop,
# serve_lock_release), and a finished unit is collected.
serve_unit_start() {
  local unit=$1 log=$2; shift 2
  systemctl --user reset-failed "$unit" >/dev/null 2>&1 || true
  systemd-run --user --quiet --collect --unit "$unit" -p WorkingDirectory="$(dirname "$log")" \
    -p StandardOutput=append:"$log" -p StandardError=append:"$log" -- "$@" ||
    die "systemd-run --user could not start unit $unit on $(hostname) (SPAWN_UNIT=1 needs a user manager)"
}

# serve_spawn PIDFILE LOG LOCKED: start SERVE_CMD with exactly SERVE_ENV in the background (on ENGINE_CPUS when set),
# under this box's GPU lock unless LOCKED is 1 (the caller holds it); PIDFILE gets the rank's own pid (not the lock
# wrapper's: a signal to it reaches the rank), written once the lock is held and the rank starts. SPAWN_UNIT=1: the
# rank runs as the transient user unit tfp-rank<R>-<run id> instead of a nohup'd child of this session.
serve_spawn() {
  local pidfile=$1 log=$2 locked=$3 lock=() pin=() wrap=() wv=WRAP$RANK
  [ "$locked" = 1 ] || lock=(flock -w "$LOCK_WAIT_S" /var/tmp/halo-gpu.lock)
  [ -n "${ENGINE_CPUS:-}" ] && pin=(taskset -c "$ENGINE_CPUS")
  [ -n "${!wv:-}" ] && read -ra wrap <<< "${!wv}"
  rm -f "$pidfile"
  local i
  if [ "$SPAWN_UNIT" = 1 ]; then
    local unit; unit=$(serve_unit "rank$RANK" "$(dirname "$pidfile")")
    : > "$log"
    serve_unit_start "$unit" "$log" "${lock[@]}" "$SERVE_TOOLS/pidexec.sh" "$pidfile" "${pin[@]}" env -i "${SERVE_ENV[@]}" "${wrap[@]}" "${SERVE_CMD[@]}"
    for i in $(seq 1 "$LOCK_WAIT_S"); do
      [ -s "$pidfile" ] && return 0
      systemctl --user is-active --quiet "$unit" || die "the rank did not start (unit $unit ended: lock wait or exec failed; $log)"
      sleep 1
    done
    systemctl --user stop "$unit" >/dev/null 2>&1 || true
    die "the GPU lock on $(hostname) was not free within ${LOCK_WAIT_S}s"
  fi
  # in the run's directory (the log's): the deployment is read-only, and a wrapper (rocprofv3) writes beside it
  (cd "$(dirname "$log")" && exec nohup "${lock[@]}" sh -c 'echo $$ > "$0"; exec "$@"' "$pidfile" "${pin[@]}" env -i "${SERVE_ENV[@]}" "${wrap[@]}" "${SERVE_CMD[@]}") </dev/null >"$log" 2>&1 &
  local wrapper=$!
  for i in $(seq 1 "$LOCK_WAIT_S"); do
    [ -s "$pidfile" ] && return 0
    kill -0 "$wrapper" 2>/dev/null || die "the rank did not start (lock wait or exec failed; $log)"
    sleep 1
  done
  die "the GPU lock on $(hostname) was not free within ${LOCK_WAIT_S}s"
}

# serve_latest: the latest run's id on this box (RUN_ROOT/latest points at it), or nothing.
serve_latest() { basename "$(readlink "$RUN_ROOT/latest" 2>/dev/null)" 2>/dev/null || true; }

# serve_pid FILE: the live pid in FILE, or nothing.
serve_pid() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null && cat "$1"; return 0; }

# serve_stop PIDFILE NAME: SIGTERM, then SIGKILL after STOP_TIMEOUT_S.
serve_stop() {
  local pid; pid=$(serve_pid "$1")
  [ -n "$pid" ] || { echo "$2: not running"; return 0; }
  kill -TERM "$pid"
  local i
  for i in $(seq 1 "$STOP_TIMEOUT_S"); do kill -0 "$pid" 2>/dev/null || { echo "$2: stopped ($pid)"; return 0; }; sleep 1; done
  kill -KILL "$pid" 2>/dev/null || true
  echo "$2: killed after ${STOP_TIMEOUT_S}s ($pid)"
}

# serve_lock_hold DIR [WAIT_S]: hold this box's GPU lock for the run (a holder process; its pid in DIR/lock.pid once
# held), waiting at most WAIT_S (default LOCK_WAIT_S); a holder that did not get it in time is taken down, never left.
# The holder (lock_watch.sh) lets the lock go when this box's rank (DIR/rank<R>.pid) ends, also when nothing stopped it.
serve_lock_hold() {
  local dir=$1 wait=${2:-$LOCK_WAIT_S} i
  rm -f "$dir/lock.pid"
  [ -n "$(serve_pid "$dir/rank$RANK.pid")" ] || rm -f "$dir/rank$RANK.pid"  # an earlier rank's, in a reused run dir
  if [ "$SPAWN_UNIT" = 1 ]; then  # the holder as a unit (tfp-lock<R>-<run id>): it must outlive this session too
    local unit; unit=$(serve_unit "lock$RANK" "$dir")
    serve_unit_start "$unit" "$dir/lock.log" flock -w "$wait" /var/tmp/halo-gpu.lock "$SERVE_TOOLS/pidexec.sh" "$dir/lock.pid" \
      "$SERVE_TOOLS/lock_watch.sh" "$dir/rank$RANK.pid"
    for i in $(seq 1 "$wait"); do
      [ -s "$dir/lock.pid" ] && return 0
      systemctl --user is-active --quiet "$unit" || break
      sleep 1
    done
    [ -s "$dir/lock.pid" ] && return 0
    systemctl --user stop "$unit" >/dev/null 2>&1 || true; rm -f "$dir/lock.pid"
    die "the GPU lock on $(hostname) was not free within ${wait}s"
  fi
  nohup flock -w "$wait" /var/tmp/halo-gpu.lock sh -c "echo \$\$ > '$dir/lock.pid'; exec '$SERVE_TOOLS/lock_watch.sh' '$dir/rank$RANK.pid'" \
    </dev/null >/dev/null 2>&1 &
  local holder=$!
  for i in $(seq 1 "$wait"); do
    [ -s "$dir/lock.pid" ] && return 0
    kill -0 "$holder" 2>/dev/null || break
    sleep 1
  done
  [ -s "$dir/lock.pid" ] && return 0
  # flock gave up, or got the lock just now: its child (the sleeping holder) and flock itself go
  pkill -P "$holder" 2>/dev/null; kill "$holder" 2>/dev/null; rm -f "$dir/lock.pid"
  die "the GPU lock on $(hostname) was not free within ${wait}s"
}

serve_lock_release() { local pid; pid=$(serve_pid "$1/lock.pid"); [ -n "$pid" ] && kill "$pid"; rm -f "$1/lock.pid"; return 0; }
