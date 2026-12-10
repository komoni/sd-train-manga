#!/usr/bin/env bash
# Container-side training entrypoint (Salad batch job, no HTTP server).
# v0.1.8 (uploadfix6, proof rerun): adds the missing PROOF
# scenario S6 start marker line (the collect-side segmenter needs
# it to attribute the ETag rejection reasons to S6). No behaviour
# change. v0.1.7 (uploadfix6): fixes from the 4th review (REVIEW-CHAPI-
# UPLOADFIX4, 9 new mandatory findings). (1) ETag validation is
# strict: only the OUTER quotes are stripped and the value must be
# 32 hex digits; contradictory duplicate ETag headers are rejected.
# (2) tar route REMOVED: upload_outputs is per-file PUT only; a
# per-file failure can no longer be rescued by a tar PUT. (3) HEAD
# verification runs on the BULK budget (not the 20s notify budget),
# and head checks distinguish verified-present / confirmed-absent
# (404) / unknown; an unverified done never suppresses failed.
# (4) Pre-processing (manifest, diag hashes, EMA, fetch) is bounded
# by the remaining time. (5) main refuses to continue without
# OUT_LOG_URL, enforces the recovery deadline, and a write_done
# failure goes through fail() (failed marker attempted) instead of
# an unmarked exit 24. (6) Suite: S6 identifies the rejection reason
# and includes a correct-ETag control case (etag-control); failed
# marker failures are no longer masked with || true in scenarios;
# S8 must prove the run_ema failure path ran (stub-invoked marker).
# v0.1.6 (uploadfix5): S8-type manifest<->object mismatch diagnosis.
# build_manifest logs a per-file [diag] manifest_hash line, the upload
# loops log [diag] preupload_hash immediately before each PUT, and the
# strict path logs [diag] postupload_hash after the per-file loop, so
# the stage at which a file's bytes diverge from the manifest (at
# manifest build / between build and upload / during the upload
# window) is identifiable from the container log alone. No behaviour
# change to upload, verification, budgets or markers.
# v0.1.5: fixes from the 3rd review (REVIEW-CHAPI-UPLOADFIX3, code 4 +
# evidence 5 mandatory findings). v0.1.4 history is in PHASE5-RESULTS.md.
# 4th-fix map: (1) header values normalised via norm_header before any
# comparison; (2) failed marker has a reserved window
# (FAILED_RESERVE_SEC) and is attempted FIRST in fail()/on_signal;
# (3) total-budget control covers pre-processing and never resets a
# per-try cap to a default when no time remains; retry sleeps are
# capped; (4) an ambiguous done PUT is HEAD-confirmed before failed
# is written, and the receiver-side both-marker rule is defined at
# head_status(); (5) PRIMARY route is now per-file PUT (production
# ~11.9GB exceeds the R2 single-PUT limit of 5GiB); tar is FALLBACK.
#
# Secret handling: this script NEVER receives R2 keys. The VM-side runner
# hands it only single-object, short-lived presigned URLs via env vars.
# Presigned URLs are bearer credentials until expiry: never echo them.
# `set -x` is forbidden in this script.
#
# Finding-by-finding map (REVIEW-CHAPI-UPLOADFIX2):
#  1. checksum is MANDATORY. upload_one returns 0 only when curl rc=0,
#     HTTP status is 2xx AND the response carries an ETag equal to the
#     local MD5 (a missing ETag is a FAILURE, never "no-etag ok").
#     verify_remote_head likewise REQUIRES the ETag to be present and
#     equal, in addition to Content-Length. The manifest itself is PUT
#     and then HEAD-verified (MANIFEST_HEAD_URL) before any output is
#     considered verified. Proof S6 exercises a real local HTTP stub
#     that returns 200 with a missing / wrong ETag and requires the
#     upload to be rejected.
#  2. Notification budget is SEPARATE from the bulk budget. log /
#     failed / done markers go through upload_notify, which is governed
#     by NOTIFY_MARGIN_SEC (default 20s) instead of TIME_MARGIN_SEC
#     (default 600s), so a nearly-expired run can still report its own
#     failure. No silent exits: a missing OUT_LOG_URL no longer aborts
#     before the failed marker is attempted, and every early exit path
#     attempts log+failed first (when the corresponding URL exists).
#     Uncatchable kills remain covered runner-side by the orphan
#     watcher (poll flags "group gone, neither marker" as an anomaly;
#     exercised in proof by the collect-side orphan check).
#  3. Partial salvage is SEPARATE from completeness. upload_outputs
#     (strict: expected-set check, done only after full verification)
#     is used ONLY on the success path. fail() and the signal handler
#     call salvage_outputs, which uploads whatever checkpoints actually
#     exist (per-file PUTs + a salvage manifest flagged partial=true)
#     and NEVER writes done. Proof S4 verifies salvage of a partial
#     set (10 of 26) with done absent.
#  4. Total time budget. URL_EXPIRES_AT is required in effect: when it
#     is unset/0 the entrypoint falls back to START_AT +
#     DEFAULT_TOTAL_BUDGET_SEC (default 19800s = 5.5h) instead of the
#     old unbounded 999999. RECOVERY_RESERVE_SEC (default 1800s) is
#     carved out at the end: training of a next character / EMA is not
#     started once remaining <= reserve, so hash+tar+upload+notify fit
#     inside the window. fetch and HEAD --max-time values are derived
#     from the remaining time. Proof S7 sets a nearly-expired deadline
#     and requires the failed notification to still land.
#  5. Fault injection is REAL. Proof S2/S3 point one per-file PUT at
#     a real refused endpoint (127.0.0.1:9) so curl really fails and
#     retries (0.1.7: with the tar route removed, that MUST fail the
#     upload); S6 uses a real local HTTP stub; S7 uses a real
#     near-expiry deadline. No scenario skips the code path it
#     claims to test.
#  6. Production shape is explicit in code: EXPECTED sets come from the
#     runner (24 raw + 2 EMA), EMA runs through run_ema() which on
#     failure removes the partial EMA file, leaves EMA_OK_FILES empty
#     for that character and lets the raw-complete upload proceed
#     (proof S8). An upload failure never reaches write_done (the
#     success path is sequential: upload_outputs && write_done).
set -uo pipefail

# [0.4.0] Presence capture for the single-char mode fail-closed checks
# in main(). Pure additions: the legacy two-character path never reads
# these, and no default below is changed by them.
ENV_GIVEN_DEFAULT_TOTAL_BUDGET_SEC="${DEFAULT_TOTAL_BUDGET_SEC+yes}"
ENV_GIVEN_BILLING_DEADLINE_EPOCH="${BILLING_DEADLINE_EPOCH+yes}"

WORK=/workspace/train
LOG="$WORK/logs/train.log"
START_AT=$(date +%s)
UPLOAD_RETRIES="${UPLOAD_RETRIES:-3}"
TIME_MARGIN_SEC="${TIME_MARGIN_SEC:-600}"
NOTIFY_MARGIN_SEC="${NOTIFY_MARGIN_SEC:-20}"
DEFAULT_TOTAL_BUDGET_SEC="${DEFAULT_TOTAL_BUDGET_SEC:-19800}"
RECOVERY_RESERVE_SEC="${RECOVERY_RESERVE_SEC:-1800}"
FAILED_RESERVE_SEC="${FAILED_RESERVE_SEC:-120}"
URL_EXPIRES_AT="${URL_EXPIRES_AT:-0}"
EMA_OK_FILES=""
# 7th fix (finding C): URL_EXPIRES_AT validation is fail-CLOSED. A
# non-numeric value used to slip past the -le test (test errors out,
# the value survives) and arithmetic on it treated it as 0/unset,
# yielding a huge bogus budget -- and possibly a negative --max-time
# downstream. Now: non-numeric or negative => already expired (no
# budget at all; every consumer refuses, and fail() still attempts
# the failed marker through its own notify path). Exactly 0 keeps
# the historical meaning "unset" => the default total budget.
URL_EXPIRES_INVALID=0
case "$URL_EXPIRES_AT" in
  ''|*[!0-9-]*|-*[!0-9]*|--*)
    echo "[train] ERROR URL_EXPIRES_AT is not a valid epoch value; treating the budget as EXPIRED (fail-closed)"
    URL_EXPIRES_INVALID=1
    URL_EXPIRES_AT=$START_AT
    ;;
  -*)
    echo "[train] ERROR URL_EXPIRES_AT is negative; treating the budget as EXPIRED (fail-closed)"
    URL_EXPIRES_INVALID=1
    URL_EXPIRES_AT=$START_AT
    ;;
  0)
    URL_EXPIRES_AT=$(( START_AT + DEFAULT_TOTAL_BUDGET_SEC ))
    ;;
esac

# 0.2.1 fix F5: the BILLING deadline is a SEPARATE clock from the
# presigned-URL expiry (URL_EXPIRES_AT, 24h). The driver passes
# BILLING_DEADLINE_EPOCH (create time + max runtime, e.g. 5.75h);
# every budget consumer below works against the EARLIER of the two
# clocks, so training / EMA / evacuation are budgeted backwards
# from the moment the external watchdog will stop+delete the
# group. EVAC_RESERVE_SEC (default = RECOVERY_RESERVE_SEC) is the
# window reserved at the end of the billing clock for evacuation.
BILLING_DEADLINE_EPOCH="${BILLING_DEADLINE_EPOCH:-0}"
case "$BILLING_DEADLINE_EPOCH" in
  ''|*[!0-9-]*|-*[!0-9]*|--*|-*)
    echo "[train] ERROR BILLING_DEADLINE_EPOCH is not a valid epoch value; treating the billing budget as EXPIRED (fail-closed)"
    BILLING_DEADLINE_EPOCH=$START_AT
    ;;
  0)
    BILLING_DEADLINE_EPOCH=$URL_EXPIRES_AT
    ;;
esac
EVAC_RESERVE_SEC="${EVAC_RESERVE_SEC:-$RECOVERY_RESERVE_SEC}"
# Fix2 (F5 residual): EVAC_RESERVE_SEC is now ACTUALLY spent in the
# budget arithmetic. Training reserves EVAC + EMA_RESERVE_SEC; EMA
# reserves EVAC; bulk PUT/HEAD work may run until only the notify +
# failed-marker reserve remains, and each PUT try is capped to an
# equal share of the remaining evacuation window divided by the
# number of files still to evacuate (UPLOAD_FILES_REMAINING, set by
# the upload loops), so one slow PUT cannot starve later files.
EMA_RESERVE_SEC="${EMA_RESERVE_SEC:-600}"
BULK_MARGIN_SEC=$(( FAILED_RESERVE_SEC + NOTIFY_MARGIN_SEC ))
export BILLING_DEADLINE_EPOCH EVAC_RESERVE_SEC EMA_RESERVE_SEC BULK_MARGIN_SEC

billing_remaining_sec() {
  echo $(( BILLING_DEADLINE_EPOCH - $(date +%s) ))
}

remaining_sec() {
  local url_rem=$(( URL_EXPIRES_AT - $(date +%s) ))
  local bill_rem=$(( BILLING_DEADLINE_EPOCH - $(date +%s) ))
  if [ "$bill_rem" -lt "$url_rem" ]; then echo "$bill_rem"; else echo "$url_rem"; fi
}

# --- upload helpers -------------------------------------------------------
# norm_header <headers-file> <name>: header VALUE with leading/trailing
# whitespace removed and internal whitespace runs (spaces/tabs)
# collapsed to one space, CR stripped. 4th-review finding 1: the old
# cut-based parsing mis-parses values preceded by a tab or multiple
# spaces and can reject a CORRECT ETag / Content-Length.
norm_header() {
  grep -i "^$2:" "$1" | head -1 | tr -d '\r' | sed -e 's/^[^:]*://' -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' -e 's/[[:space:]][[:space:]]*/ /g'
}
# extract_etag <headers-file>: strict ETag extraction (6th fix 1).
# Strips ONLY the outer pair of quotes, then requires exactly 32 hex
# digits. Any other shape (embedded quotes, wrong length, non-hex)
# yields an empty string = rejection. If the response carries
# multiple ETag headers with DIFFERENT values, that contradiction
# also yields an empty string (the old head -1 silently ignored it).
extract_etag() {
  local vals v norm distinct
  vals=$(grep -i "^etag:" "$1" 2>/dev/null | tr -d '\r' | sed -e 's/^[^:]*://' -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')
  [ -n "$vals" ] || { echo ""; return; }
  distinct=$(printf '%s\n' "$vals" | sort -u | wc -l)
  if [ "$distinct" -gt 1 ]; then
    echo ""
    return
  fi
  v=$(printf '%s\n' "$vals" | head -1)
  case "$v" in
    \"*\") v="${v#\"}"; v="${v%\"}" ;;
  esac
  v=$(printf '%s' "$v" | tr 'A-F' 'a-f')
  if printf '%s' "$v" | grep -Eq '^[0-9a-f]{32}$'; then
    printf '%s' "$v"
  else
    echo ""
  fi
}
# capped_sleep <wanted> <margin>: never sleep past deadline-margin
# (4th-review finding 3).
# Fix3 (A): CUMULATIVE per-file evacuation deadline. Before working on
# one file, the upload loops call evac_begin_file <files_left>, which
# sets EVAC_FILE_DEADLINE_EPOCH = now + (usable evac window / files
# left). ALL operations for that file -- every PUT retry, the retry
# sleeps, and the HEAD verification (up to 3 tries) -- are capped by
# this SAME deadline, so retries+HEAD of file N can never consume the
# evacuation share reserved for files N+1..end. This replaces the
# Fix2 behaviour where the share applied only per PUT try and HEAD
# had its own uncapped-by-share budget (max 120s x3).
EVAC_FILE_DEADLINE_EPOCH="${EVAC_FILE_DEADLINE_EPOCH:-0}"
evac_begin_file() {
  local files_left="${1:-1}" rem usable share now
  case "$files_left" in ''|*[!0-9]*|0) files_left=1 ;; esac
  rem=$(remaining_sec); now=$(date +%s)
  usable=$(( rem - BULK_MARGIN_SEC ))
  if [ "$usable" -le 0 ]; then EVAC_FILE_DEADLINE_EPOCH=$now; else share=$(( usable / files_left )); [ "$share" -lt 1 ] && share=1; EVAC_FILE_DEADLINE_EPOCH=$(( now + share )); fi
  export EVAC_FILE_DEADLINE_EPOCH
  echo "[train] evac file budget: files_left=${files_left} share_sec=$(( EVAC_FILE_DEADLINE_EPOCH - now )) deadline=${EVAC_FILE_DEADLINE_EPOCH}"
}
evac_file_remaining() {
  local d="${EVAC_FILE_DEADLINE_EPOCH:-0}" now
  now=$(date +%s)
  case "$d" in ''|*[!0-9]*|0) echo 999999; return ;; esac
  echo $(( d - now ))
}
capped_sleep() {
  local want="$1" margin="$2" rem avail
  rem=$(remaining_sec)
  avail=$(( rem - margin ))
  [ "$avail" -le 0 ] && return 0
  [ "$want" -gt "$avail" ] && want="$avail"
  [ "$want" -gt 0 ] && sleep "$want"
  return 0
}

# upload_one <file> <url>: streaming PUT for BULK objects. Returns 0
# only when curl exits 0 AND HTTP status is 2xx AND the response ETag
# is present and equals the local MD5 (finding 1: ETag is mandatory).
# Governed by the bulk budget (TIME_MARGIN_SEC).
upload_one() {
  local file="$1" url="$2" attempt rc code headers etag rawetag md5 size per_try rem
  [ -f "$file" ] || { echo "[train] upload skipped (no file): $(basename "$file")"; return 1; }
  [ -n "$url" ] || { echo "[train] upload skipped (no URL): $(basename "$file")"; return 1; }
  size=$(stat -c %s "$file")
  md5=$(md5sum "$file" | cut -d' ' -f1)
  attempt=1
  while [ "$attempt" -le "$UPLOAD_RETRIES" ]; do
    rem=$(remaining_sec)
    if [ "$rem" -le "$BULK_MARGIN_SEC" ]; then
      echo "[train] upload $(basename "$file"): evacuation budget exhausted (remaining=${rem}s <= bulk_margin=${BULK_MARGIN_SEC}s); not attempting"
      return 1
    fi
    # Fix2: per-try time is INSIDE the evacuation budget: an equal
    # share of the usable window per remaining file (min 1 file).
    local files_left="${UPLOAD_FILES_REMAINING:-1}"
    case "$files_left" in ''|*[!0-9]*|0) files_left=1 ;; esac
    per_try=$(( (rem - BULK_MARGIN_SEC) / files_left ))
    # Fix3 (A): the per-file cumulative deadline caps this try too.
    local efr; efr=$(evac_file_remaining)
    if [ "$efr" -le 0 ]; then echo "[train] upload $(basename "$file"): per-file evac deadline passed; FAIL to preserve later files"; return 1; fi
    [ "$per_try" -gt "$efr" ] && per_try=$efr
    [ "$per_try" -gt 900 ] && per_try=900
    [ "$per_try" -lt 1 ] && per_try=1
    headers=$(mktemp)
    code=$(curl -sS -o /dev/null -D "$headers" -w "%{http_code}" --max-time "$per_try" -T "$file" "$url" 2>/dev/null)
    rc=$?
    if [ "$rc" -ne 0 ]; then
      echo "[train] upload $(basename "$file") size=${size} attempt=${attempt} curl_rc=${rc} http=${code} -> FAIL (transport)"
      rm -f "$headers"
      capped_sleep $((attempt * 5)) "$BULK_MARGIN_SEC"; attempt=$((attempt + 1)); continue
    fi
    case "$code" in
      200|201|204) ;;
      *)
        echo "[train] upload $(basename "$file") size=${size} attempt=${attempt} curl_rc=0 http=${code} -> FAIL (status)"
        rm -f "$headers"
        capped_sleep $((attempt * 5)) "$BULK_MARGIN_SEC"; attempt=$((attempt + 1)); continue ;;
    esac
    rawetag=$(norm_header "$headers" "etag")
    etag=$(extract_etag "$headers")
    rm -f "$headers"
    if [ -z "$etag" ]; then
      if [ -n "$rawetag" ]; then
        echo "[train] upload $(basename "$file") attempt=${attempt} http=${code} -> FAIL (ETag invalid format; strict validation)"
      else
        echo "[train] upload $(basename "$file") attempt=${attempt} http=${code} -> FAIL (ETag missing; checksum mandatory)"
      fi
      capped_sleep $((attempt * 5)) "$BULK_MARGIN_SEC"; attempt=$((attempt + 1)); continue
    fi
    if [ "$etag" != "$md5" ]; then
      echo "[train] upload $(basename "$file") attempt=${attempt} http=${code} etag MISMATCH -> FAIL (integrity)"
      capped_sleep $((attempt * 5)) "$BULK_MARGIN_SEC"; attempt=$((attempt + 1)); continue
    fi
    echo "[train] upload $(basename "$file") size=${size} attempt=${attempt} curl_rc=0 http=${code} etag_verified=yes etag=${etag} md5=${md5}"
    return 0
  done
  echo "[train] ERROR upload failed after ${UPLOAD_RETRIES} attempts: $(basename "$file") size=${size}"
  return 1
}

# upload_notify <file> <url>: small control objects (log / failed /
# done). Separate NOTIFY budget (finding 2): only NOTIFY_MARGIN_SEC is
# reserved, and the ETag rule is the same mandatory rule as bulk.
upload_notify() {
  local file="$1" url="$2" attempt rc code headers etag rawetag md5 size per_try rem
  [ -f "$file" ] || { echo "[train] notify skipped (no file): $(basename "$file")"; return 1; }
  [ -n "$url" ] || { echo "[train] notify skipped (no URL): $(basename "$file")"; return 1; }
  size=$(stat -c %s "$file")
  md5=$(md5sum "$file" | cut -d' ' -f1)
  attempt=1
  while [ "$attempt" -le "$UPLOAD_RETRIES" ]; do
    rem=$(remaining_sec)
    if [ "$rem" -le "$NOTIFY_MARGIN_SEC" ]; then
      echo "[train] notify $(basename "$file"): notify budget exhausted (remaining=${rem}s <= notify_margin=${NOTIFY_MARGIN_SEC}s); not attempting"
      return 1
    fi
    per_try=$(( rem - NOTIFY_MARGIN_SEC ))
    [ "$per_try" -gt 120 ] && per_try=120
    headers=$(mktemp)
    code=$(curl -sS -o /dev/null -D "$headers" -w "%{http_code}" --max-time "$per_try" -T "$file" "$url" 2>/dev/null)
    rc=$?
    if [ "$rc" -ne 0 ]; then
      echo "[train] notify $(basename "$file") size=${size} attempt=${attempt} curl_rc=${rc} http=${code} -> FAIL (transport)"
      rm -f "$headers"
      capped_sleep $((attempt * 2)) "$NOTIFY_MARGIN_SEC"; attempt=$((attempt + 1)); continue
    fi
    case "$code" in
      200|201|204) ;;
      *)
        echo "[train] notify $(basename "$file") size=${size} attempt=${attempt} curl_rc=0 http=${code} -> FAIL (status)"
        rm -f "$headers"
        capped_sleep $((attempt * 2)) "$NOTIFY_MARGIN_SEC"; attempt=$((attempt + 1)); continue ;;
    esac
    rawetag=$(norm_header "$headers" "etag")
    etag=$(extract_etag "$headers")
    rm -f "$headers"
    if [ -z "$etag" ]; then
      if [ -n "$rawetag" ]; then
        echo "[train] notify $(basename "$file") attempt=${attempt} http=${code} -> FAIL (ETag invalid format; strict validation)"
      else
        echo "[train] notify $(basename "$file") attempt=${attempt} http=${code} -> FAIL (ETag missing; checksum mandatory)"
      fi
      capped_sleep $((attempt * 2)) "$NOTIFY_MARGIN_SEC"; attempt=$((attempt + 1)); continue
    fi
    if [ "$etag" != "$md5" ]; then
      echo "[train] notify $(basename "$file") attempt=${attempt} http=${code} etag MISMATCH -> FAIL (integrity)"
      capped_sleep $((attempt * 2)) "$NOTIFY_MARGIN_SEC"; attempt=$((attempt + 1)); continue
    fi
    echo "[train] notify $(basename "$file") size=${size} attempt=${attempt} curl_rc=0 http=${code} etag_verified=yes etag=${etag} md5=${md5}"
    return 0
  done
  echo "[train] ERROR notify failed after ${UPLOAD_RETRIES} attempts: $(basename "$file") size=${size}"
  return 1
}

# verify_remote_head <file> <head_url>: presigned HEAD; returns 0 only
# when curl rc=0, status 2xx, Content-Length equals the local size AND
# the ETag is present and equals the local MD5 (finding 1). 6th fix:
# HEAD verification is BULK work and is governed by TIME_MARGIN_SEC,
# NOT by the 20s notify budget -- previously a long HEAD verification
# could consume the entire window the done/failed notifications
# needed. Short retries for transient HEAD errors; --max-time is
# derived from the remaining time.
verify_remote_head() {
  local file="$1" url="$2" attempt rc code headers clen etag rawetag size md5 per_try rem
  [ -n "$url" ] || { echo "[train] verify: no HEAD URL for $(basename "$file")"; return 1; }
  size=$(stat -c %s "$file")
  md5=$(md5sum "$file" | cut -d' ' -f1)
  attempt=1
  while [ "$attempt" -le 3 ]; do
    rem=$(remaining_sec)
    if [ "$rem" -le "$BULK_MARGIN_SEC" ]; then
      echo "[train] verify HEAD $(basename "$file"): evacuation budget exhausted (remaining=${rem}s <= bulk_margin=${BULK_MARGIN_SEC}s); FAIL without attempting"
      return 1
    fi
    per_try=$(( rem - BULK_MARGIN_SEC ))
    # Fix3 (A): HEAD verification spends from the SAME per-file
    # cumulative deadline as the PUT it verifies (previously it had
    # an independent max 120s x3 budget that starved later files).
    local efr; efr=$(evac_file_remaining)
    if [ "$efr" -le 0 ]; then echo "[train] verify HEAD $(basename "$file"): per-file evac deadline passed; FAIL to preserve later files"; return 1; fi
    [ "$per_try" -gt "$efr" ] && per_try=$efr
    [ "$per_try" -gt 120 ] && per_try=120
    headers=$(mktemp)
    code=$(curl -sS --head -o /dev/null -D "$headers" -w "%{http_code}" --max-time "$per_try" "$url" 2>/dev/null)
    rc=$?
    if [ "$rc" -ne 0 ]; then
      echo "[train] verify HEAD $(basename "$file") attempt=${attempt} curl_rc=${rc} http=${code} -> retry"
      rm -f "$headers"; capped_sleep $((attempt * 3)) "$BULK_MARGIN_SEC"; attempt=$((attempt + 1)); continue
    fi
    case "$code" in 200|201|204) ;; *) echo "[train] verify HEAD $(basename "$file") attempt=${attempt} http=${code} -> retry"; rm -f "$headers"; capped_sleep $((attempt * 3)) "$BULK_MARGIN_SEC"; attempt=$((attempt + 1)); continue ;; esac
    clen=$(norm_header "$headers" "content-length")
    rawetag=$(norm_header "$headers" "etag")
    etag=$(extract_etag "$headers")
    rm -f "$headers"
    if [ "$clen" != "$size" ]; then
      echo "[train] verify HEAD $(basename "$file") size MISMATCH remote=${clen} local=${size} -> FAIL"
      return 1
    fi
    if [ -z "$etag" ]; then
      if [ -n "$rawetag" ]; then
        echo "[train] verify HEAD $(basename "$file") -> FAIL (ETag invalid format; strict validation)"
      else
        echo "[train] verify HEAD $(basename "$file") -> FAIL (ETag missing; checksum mandatory)"
      fi
      return 1
    fi
    if [ "$etag" != "$md5" ]; then
      echo "[train] verify HEAD $(basename "$file") etag MISMATCH -> FAIL"
      return 1
    fi
    echo "[train] verify HEAD $(basename "$file") remote size+etag match local (size=${size} etag=${etag} md5=${md5})"
    return 0
  done
  echo "[train] verify HEAD $(basename "$file") -> FAIL (retries exhausted)"
  return 1
}

# done_verified_present: HEAD DONE_HEAD_URL and classify the done
# marker as 0=verified present (200 AND the local done.json exists
# AND ETag==its MD5 and Content-Length==its size), 1=confirmed
# absent (404), 2=unknown (any other outcome). 6th fix: the old code
# treated any HTTP 200 as a real done -- even a corrupt object --
# and let it suppress the failed marker; and it could not tell
# "unknown" from "absent". 7th fix (finding A): without a local
# done.json there is nothing to verify the remote object against,
# so a bare 200 + well-formed ETag + positive length is NO LONGER
# "verified" -- it is unknown (2). A stale done object from an
# earlier attempt must never suppress this run's failed marker.
done_verified_present() {
  local url="${DONE_HEAD_URL:-}" headers code clen etag
  [ -n "$url" ] || return 2
  headers=$(mktemp)
  code=$(curl -sS --head -o /dev/null -D "$headers" -w "%{http_code}" --max-time 30 "$url" 2>/dev/null)
  local rc=$?
  if [ "$rc" -ne 0 ]; then rm -f "$headers"; return 2; fi
  if [ "$code" = "404" ]; then rm -f "$headers"; return 1; fi
  if [ "$code" != "200" ]; then rm -f "$headers"; return 2; fi
  clen=$(norm_header "$headers" "content-length")
  etag=$(extract_etag "$headers")
  rm -f "$headers"
  [ -n "$etag" ] || return 2
  case "$clen" in ''|*[!0-9]*) return 2 ;; esac
  [ "$clen" -gt 0 ] || return 2
  if [ -f "$WORK/done.json" ]; then
    local lmd5 lsize
    lmd5=$(md5sum "$WORK/done.json" | cut -d' ' -f1)
    lsize=$(stat -c %s "$WORK/done.json")
    if [ "$etag" = "$lmd5" ] && [ "$clen" = "$lsize" ]; then return 0; fi
    return 2
  fi
  # 7th fix (finding A): no local done.json => cannot verify =>
  # unknown, never verified.
  return 2
}

# head_status <url>: HTTP status of a presigned HEAD, or 000.
head_status() {
  local url="${1:-}" rem per_try
  [ -n "$url" ] || { echo "000"; return; }
  rem=$(remaining_sec)
  per_try=$(( rem - 5 ))
  [ "$per_try" -gt 30 ] && per_try=30
  [ "$per_try" -le 0 ] && { echo "000"; return; }
  curl -sS --head -o /dev/null -w "%{http_code}" --max-time "$per_try" "$url" 2>/dev/null || echo "000"
}

# MARKER RULE (4th-review finding 4, REVISED by 5th-review finding
# E in the 7th fix): done and failed are independent single-object
# PUTs, so both can exist when a done PUT was stored but its
# response was lost. The receiver MUST interpret the pair as
# follows (conservative, failed wins):
#   failed present -> the run is FAILED, even if done also exists.
#                    An ambiguous completion is retried, never
#                    silently accepted. (Salvage files, if any, are
#                    partial recovery, never a completion.)
#   done only      -> the run is COMPLETE, provided the manifest
#                    for the same prefix verifies (size/SHA-256 per
#                    file) AND the artifacts were actually retrieved
#                    and verified by the receiver (7th fix, K).
#   neither        -> in progress or orphaned (runner-side watcher).
# Sender side: write_done confirms an ambiguous done PUT by a
# VERIFIED HEAD (local done.json exists and ETag+length match)
# before ever writing failed, and upload_failed_marker refuses to
# write failed when a done object is VERIFIED present (7th fix A:
# a merely-200/unverifiable done no longer suppresses failed).

upload_log() {
  if [ -z "${OUT_LOG_URL:-}" ]; then
    echo "[train] WARNING OUT_LOG_URL unset; log cannot be uploaded"
    return 1
  fi
  # Upload a frozen snapshot, not the file tee is still writing to.
  local snap="$WORK/logs/train-upload-snapshot.log"
  cp "$LOG" "$snap" 2>/dev/null || return 1
  # Return the REAL status (4th-review optional 1: a trailing echo
  # used to mask a failed send as success).
  if upload_notify "$snap" "$OUT_LOG_URL"; then
    return 0
  fi
  echo "[train] WARNING log upload failed"
  return 1
}

upload_failed_marker() {
  if [ -z "${FAILED_URL:-}" ]; then
    echo "[train] ERROR FAILED_URL unset; cannot raise failed marker (reason: $1)"
    return 1
  fi
  # Both-marker guard (finding 4 + 6th fix): skip failed ONLY when
  # the done marker is VERIFIED present (ETag/length checked). A
  # merely-200 or unknown done must NOT suppress the failed marker.
  done_verified_present
  local dvp=$?
  if [ "$dvp" = "0" ]; then
    echo "[train] failed marker SKIPPED: done marker verified present remotely (both-marker rule)"
    return 0
  fi
  if [ "$dvp" = "2" ]; then
    echo "[train] WARNING done marker existence UNKNOWN (unverified); writing failed marker anyway"
  fi
  echo "{\"run_id\": \"${RUN_ID:-unknown}\", \"failed_at\": \"$(date -u +%FT%TZ)\", \"reason\": \"$1\"}" > "$WORK/failed.json"
  if upload_notify "$WORK/failed.json" "$FAILED_URL"; then
    return 0
  fi
  echo "[train] WARNING failed marker upload failed"
  return 1
}

file_url() {
  python3 -c '
import json, os, sys
try:
    m = json.loads(os.environ.get("OUT_FILE_URLS_JSON") or "{}")
except Exception:
    m = {}
sys.stdout.write(m.get(sys.argv[1], ""))
' "$1"
}

file_head_url() {
  python3 -c '
import json, os, sys
try:
    m = json.loads(os.environ.get("OUT_FILE_HEAD_URLS_JSON") or "{}")
except Exception:
    m = {}
sys.stdout.write(m.get(sys.argv[1], ""))
' "$1"
}

# check_expected: actual *.safetensors set must equal EXPECTED_FILES_JSON
# (mandatory) plus any EMA_OK_FILES, with EXPECTED_OPTIONAL_JSON allowed
# either way. Any other extra file fails the check. STRICT path only.
check_expected() {
  python3 - <<'PYEOF'
import json, os, glob, sys
work = os.environ.get("WORK", "/workspace/train")
actual = sorted(os.path.basename(p) for p in glob.glob(os.path.join(work, "outputs", "*.safetensors")))
def load(name):
    try:
        return list(json.loads(os.environ.get(name) or "[]"))
    except Exception:
        return []
mandatory = load("EXPECTED_FILES_JSON")
optional = load("EXPECTED_OPTIONAL_JSON")
ema_ok = [x for x in os.environ.get("EMA_OK_FILES", "").split() if x]
expected = sorted(set(mandatory) | set(ema_ok))
allowed = sorted(set(expected) | set(optional))
missing = [x for x in expected if x not in actual]
extra = [x for x in actual if x not in allowed]
print(f"[train] expected check: actual={len(actual)} expected={len(expected)} missing={missing} extra={extra}")
sys.exit(1 if (missing or extra) else 0)
PYEOF
}

# build_manifest <dest> <partial:0|1>: name/size/sha256 per CURRENT
# output file. Used by the strict path (partial=0) and by salvage
# (partial=1, whatever exists at call time).
build_manifest() {
  local dest="$1" partial="${2:-0}"
  # 6th fix: manifest generation is bounded by the remaining bulk
  # budget. The python side gets an absolute deadline (expiry minus
  # bulk margin) and aborts between files when it passes.
  local deadline=$(( URL_EXPIRES_AT - TIME_MARGIN_SEC ))
  MANIFEST_DEST="$dest" MANIFEST_PARTIAL="$partial" MANIFEST_DEADLINE="$deadline" python3 - <<'PYEOF'
import hashlib, json, os, glob, sys, time
work = os.environ.get("WORK", "/workspace/train")
deadline = int(os.environ.get("MANIFEST_DEADLINE") or 0)
files = []
for p in sorted(glob.glob(os.path.join(work, "outputs", "*.safetensors"))):
    if deadline and time.time() > deadline:
        print(f"[train] manifest build ABORTED: bulk deadline passed after {len(files)} files")
        sys.exit(3)
    h = hashlib.sha256()
    m = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
            m.update(chunk)
    files.append({"name": os.path.basename(p), "size": os.path.getsize(p), "sha256": h.hexdigest()})
    print(f"[diag] manifest_hash name={os.path.basename(p)} sha256={h.hexdigest()} size={os.path.getsize(p)}")
    print(f"[diag] manifest_md5 name={os.path.basename(p)} md5={m.hexdigest()} size={os.path.getsize(p)}")
manifest = {"run_id": os.environ.get("RUN_ID", "unknown"), "files": files,
            "partial": os.environ.get("MANIFEST_PARTIAL", "0") == "1",
            "total_bytes": sum(f["size"] for f in files)}
if manifest["partial"]:
    # 4th-review optional 2: a salvage manifest is the LOCAL list of
    # files present before upload, NOT a verified-retrieved list.
    manifest["note"] = "salvage manifest: local pre-upload listing (partial=true); individual files are verified per-file by ETag+HEAD during salvage, but this manifest itself is not a retrieval-verified list"
with open(os.environ["MANIFEST_DEST"], "w") as f:
    json.dump(manifest, f)
print(f"[train] manifest built: files={len(files)} total_bytes={manifest['total_bytes']} partial={manifest['partial']}")
PYEOF
}

# diag_hash <stage> <file>: uploadfix5 diagnosis. Logs the file's
# CURRENT sha256+size under a stage label (preupload_hash /
# postupload_hash; manifest_hash is logged inside build_manifest).
diag_hash() {
  local stage="$1" file="$2" sha size rem budget
  [ -f "$file" ] || { echo "[diag] ${stage} name=$(basename "$file") MISSING"; return 0; }
  # 6th fix: diagnostic hashing is bounded by the remaining bulk
  # budget; on timeout the hash is recorded as SKIPPED, not fatal.
  rem=$(remaining_sec); budget=$(( rem - BULK_MARGIN_SEC ))
  if [ "$budget" -le 0 ]; then echo "[diag] ${stage} name=$(basename "$file") SKIPPED (no bulk time)"; return 0; fi
  sha=$(timeout "$budget" sha256sum "$file" | cut -d' ' -f1) || { echo "[diag] ${stage} name=$(basename "$file") SKIPPED (hash timeout)"; return 0; }
  size=$(stat -c %s "$file")
  echo "[diag] ${stage} name=$(basename "$file") sha256=${sha} size=${size}"
}

# --- 0.2.0 rebuild: per-character incremental upload -------------------
# UPLOADED_LIST records basenames already PUT + ETag/HEAD verified in
# this container run. upload_char_now uploads ONE character's files as
# soon as that character is finished (training + EMA), instead of
# waiting for both characters and doing one end-of-run pass.
UPLOADED_LIST="$WORK/uploaded.txt"

mark_uploaded() { grep -qx "$1" "$UPLOADED_LIST" 2>/dev/null || echo "$1" >> "$UPLOADED_LIST"; }
is_uploaded() { [ -f "$UPLOADED_LIST" ] && grep -qx "$1" "$UPLOADED_LIST"; }

# upload_char_now <char>: per-file PUT (ETag=MD5 + HEAD verified via
# upload_one/verify_remote_head) for every <char>*.safetensors present.
upload_char_now() {
  local char="$1" f base url hurl ok=1 count=0 left=0
  touch "$UPLOADED_LIST"
  for f in "$WORK/outputs/${char}"*.safetensors; do
    [ -e "$f" ] || continue
    is_uploaded "$(basename "$f")" || left=$((left + 1))
  done
  for f in "$WORK/outputs/${char}"*.safetensors; do
    [ -e "$f" ] || continue
    base=$(basename "$f")
    is_uploaded "$base" && { count=$((count+1)); continue; }
    UPLOAD_FILES_REMAINING=$left; export UPLOAD_FILES_REMAINING
    evac_begin_file "$left"
    url=$(file_url "$base"); hurl=$(file_head_url "$base")
    if [ -z "$url" ]; then echo "[train] ERROR no per-file PUT URL for $base"; ok=0; continue; fi
    diag_hash preupload_hash "$f"
    if upload_one "$f" "$url" && verify_remote_head "$f" "$hurl"; then
      mark_uploaded "$base"; count=$((count+1)); left=$((left - 1))
      echo "[train] incremental upload ok: $base"
    else
      ok=0; echo "[train] ERROR incremental upload failed: $base"
    fi
  done
  echo "[train] upload_char_now $char: files=${count} ok=${ok}"
  [ "$ok" = "1" ] && [ "$count" -gt 0 ]
}

# upload_outputs: STRICT success path. ONLY ROUTE (6th fix): PER-FILE
# PUTs. The production total is ~11.9GB and the R2 single-PUT limit
# is 5GiB (4.995GiB), so a single outputs.tar.gz PUT CANNOT carry
# production output. The old tar FALLBACK (which could still return
# success in 0.1.6) was REMOVED in 0.1.7: if any per-file PUT/HEAD
# verification fails, upload_outputs fails. Returns 0 only when the
# outputs are verifiably in R2: expected-set check + manifest PUT +
# manifest HEAD verification, then EVERY per-file PUT (ETag + HEAD
# verified). Pre-processing is inside the total time budget: the
# manifest build carries an absolute deadline (see build_manifest).
upload_outputs() {
  if ! ls "$WORK/outputs"/*.safetensors >/dev/null 2>&1; then
    echo "[train] upload_outputs: no safetensors present"
    return 1
  fi
  if [ "$(remaining_sec)" -le "$TIME_MARGIN_SEC" ]; then
    echo "[train] upload_outputs: bulk budget exhausted before pre-processing (remaining=$(remaining_sec)s)"
    return 1
  fi
  check_expected || { echo "[train] ERROR expected-set check failed; outputs NOT verified"; return 1; }
  build_manifest "$WORK/manifest.json" 0 || return 1
  if [ -n "${MANIFEST_URL:-}" ]; then
    upload_one "$WORK/manifest.json" "$MANIFEST_URL" || { echo "[train] ERROR manifest upload failed"; return 1; }
    if [ -n "${MANIFEST_HEAD_URL:-}" ]; then
      verify_remote_head "$WORK/manifest.json" "$MANIFEST_HEAD_URL" || { echo "[train] ERROR manifest HEAD verification failed"; return 1; }
    else
      echo "[train] ERROR MANIFEST_HEAD_URL unset; manifest cannot be verified"
      return 1
    fi
  else
    echo "[train] ERROR MANIFEST_URL unset; cannot publish verification manifest"
    return 1
  fi
  # PRIMARY: per-file PUTs (each ~456MB at production size, far below
  # the single-PUT limit).
  local f base url hurl ok=1 count=0 left=0
  for f in "$WORK/outputs"/*.safetensors; do is_uploaded "$(basename "$f")" || left=$((left + 1)); done
  for f in "$WORK/outputs"/*.safetensors; do
    base=$(basename "$f")
    if is_uploaded "$base"; then evac_begin_file 1; else UPLOAD_FILES_REMAINING=$left; export UPLOAD_FILES_REMAINING; evac_begin_file "$left"; fi
    url=$(file_url "$base")
    if [ -z "$url" ]; then
      echo "[train] ERROR no per-file PUT URL for $base"
      ok=0
      continue
    fi
    hurl=$(file_head_url "$base")
    count=$((count + 1))
    if is_uploaded "$base" && verify_remote_head "$f" "$hurl"; then
      echo "[train] upload_outputs: $base already uploaded incrementally and HEAD-verified; skipping re-PUT"
      continue
    fi
    diag_hash preupload_hash "$f"
    if upload_one "$f" "$url" && verify_remote_head "$f" "$hurl"; then
      mark_uploaded "$base"; left=$((left - 1))
      :
    else
      ok=0; left=$((left - 1)); [ "$left" -lt 0 ] && left=0
    fi
  done
  # uploadfix5 diagnosis: re-hash every output AFTER the upload loop.
  # A postupload_hash that differs from manifest_hash/preupload_hash
  # proves the local file changed during the upload window itself.
  local pf
  for pf in "$WORK/outputs"/*.safetensors; do
    diag_hash postupload_hash "$pf"
  done
  if [ "$ok" = "1" ] && [ "$count" -gt 0 ]; then
    echo "[train] outputs verified via per-file PUTs (only route, files=${count})"
    return 0
  fi
  echo "[train] ERROR outputs upload NOT verified (per-file route incomplete; tar route was REMOVED in 0.1.7 -- per-file PUT is the only route)"
  return 1
}

# salvage_outputs: PARTIAL recovery (finding 3). Uploads whatever
# checkpoints exist right now, per-file, each ETag+HEAD verified, plus
# a salvage manifest flagged partial=true. No expected-set check, and
# NEVER writes done. Returns 0 when at least one file was salvaged.
salvage_outputs() {
  if ! ls "$WORK/outputs"/*.safetensors >/dev/null 2>&1; then
    echo "[train] salvage: no safetensors present; nothing to salvage"
    return 1
  fi
  # Fix3 (C): the salvage manifest is built LOCALLY ONLY at this
  # point and is NOT published yet. Publishing it before the per-file
  # PUTs let collect's stability check succeed while the transfer was
  # still running (the manifest never changed during the transfer).
  # It is published AFTER the PUT loop below, followed by a separate
  # completion marker (salvage-complete.json) that can only appear
  # once every PUT has finished; collect waits for that marker.
  build_manifest "$WORK/manifest-salvage.json" 1 || true
  local f base url hurl saved=0 failed=0 total=0
  for f in "$WORK/outputs"/*.safetensors; do total=$((total + 1)); done
  for f in "$WORK/outputs"/*.safetensors; do
    UPLOAD_FILES_REMAINING=$(( total - saved - failed )); export UPLOAD_FILES_REMAINING
    evac_begin_file $(( total - saved - failed ))
    base=$(basename "$f")
    url=$(file_url "$base")
    if [ -z "$url" ]; then
      echo "[train] salvage: no per-file PUT URL for $base"
      failed=$((failed + 1))
      continue
    fi
    hurl=$(file_head_url "$base")
    diag_hash preupload_hash "$f"
    if upload_one "$f" "$url" && verify_remote_head "$f" "$hurl"; then
      saved=$((saved + 1))
    else
      failed=$((failed + 1))
    fi
  done
  echo "[train] salvage transfers done: saved=${saved} failed=${failed}; publishing salvage manifest + completion marker NOW (post-transfer)"
  EVAC_FILE_DEADLINE_EPOCH=0; export EVAC_FILE_DEADLINE_EPOCH; UPLOAD_FILES_REMAINING=1; export UPLOAD_FILES_REMAINING
  if [ -n "${SALVAGE_MANIFEST_URL:-}" ] && [ -f "$WORK/manifest-salvage.json" ]; then
    upload_one "$WORK/manifest-salvage.json" "$SALVAGE_MANIFEST_URL" || echo "[train] WARNING salvage manifest upload failed"
  fi
  if [ -n "${SALVAGE_COMPLETE_URL:-}" ]; then
    printf '{"run_id":"%s","saved":%s,"failed":%s,"complete":true}\n' "${RUN_ID:-unknown}" "$saved" "$failed" > "$WORK/salvage-complete.json"
    upload_one "$WORK/salvage-complete.json" "$SALVAGE_COMPLETE_URL" || echo "[train] WARNING salvage completion marker upload failed"
  fi
  [ "$saved" -gt 0 ]
}

fail() {
  echo "[train] FAILED: $1"
  # 4th-review finding 2: the FAILED marker has its own reserved
  # window (FAILED_RESERVE_SEC) and is attempted FIRST, so a log send
  # can never consume the time the failed marker needs. Salvage runs
  # only when time remains beyond bulk margin + failed reserve, so a
  # run inside the bulk margin still ends WITH a marker, never
  # unmarked. done is NEVER written here.
  upload_failed_marker "$1" || true
  upload_log || true
  if [ "$(remaining_sec)" -gt $(( BULK_MARGIN_SEC + FAILED_RESERVE_SEC )) ]; then
    salvage_outputs || true
    # Fix2 (new-must): the failed marker is RE-SENT after salvage, so
    # the LAST failed.json write means "salvage finished". Collect
    # additionally waits for a stable salvage manifest before it
    # stop+deletes the group.
    upload_failed_marker "$1 (post-salvage)" || true
    upload_log || true
  else
    echo "[train] fail: remaining time inside bulk margin + failed reserve; bulk salvage skipped (failed marker already attempted)"
  fi
  exit "${2:-1}"
}

on_signal() {
  echo "[train] SIGNAL $1 received; raising failed marker first, then salvaging"
  upload_failed_marker "signal $1" || true
  upload_log || true
  if [ "$(remaining_sec)" -gt $(( BULK_MARGIN_SEC + FAILED_RESERVE_SEC )) ]; then
    salvage_outputs || true
    upload_failed_marker "signal $1 (post-salvage)" || true
    upload_log || true
  fi
  exit 129
}

fetch() { # url dest
  local url="${1:-}" dest="${2:-}"
  if [ -z "$url" ] || [ -z "$dest" ]; then
    echo "[train] fetch: missing url or dest"
    return 1
  fi
  echo "[train] fetching $(basename "$dest")"
  local rem total per_try retry_window
  rem=$(remaining_sec)
  if [ "$rem" -le "$NOTIFY_MARGIN_SEC" ]; then
    echo "[train] fetch: no time left (remaining=${rem}s); FAIL without attempting"
    return 1
  fi
  # 7th fix (finding B): --retry-max-time is NOT a total budget; it
  # only bounds when a NEW retry may START, and the attempt started
  # just before it may then run for another full --max-time, so the
  # old form could take ~2x the remaining time. Now the arithmetic
  # is explicit: total = rem - notify margin (capped 1800s),
  # per-try --max-time = ceil(total/2), --retry-max-time =
  # total - per_try (so retry window + one full attempt <= total),
  # and the whole curl is additionally wrapped in `timeout total`
  # as a hard outer bound.
  total=$(( rem - NOTIFY_MARGIN_SEC ))
  [ "$total" -gt 1800 ] && total=1800
  per_try=$(( (total + 1) / 2 ))
  retry_window=$(( total - per_try ))
  timeout "$total" curl -fsSL --retry 3 --retry-max-time "$retry_window" --max-time "$per_try" -o "$dest.part" "$url" || return 1
  mv "$dest.part" "$dest"
}

write_done() {
  echo "{\"run_id\": \"${RUN_ID:-unknown}\", \"finished_at\": \"$(date -u +%FT%TZ)\"}" > "$WORK/done.json"
  if [ -z "${DONE_URL:-}" ]; then
    echo "[train] ERROR DONE_URL unset; success cannot be signalled"
    upload_log || true
    upload_failed_marker "DONE_URL unset" || true
    return 1
  fi
  if upload_notify "$WORK/done.json" "$DONE_URL"; then
    return 0
  fi
  # Finding 4 + 6th fix: the PUT may have been STORED even though
  # its response (ETag) was lost. Confirm by a VERIFIED HEAD (ETag +
  # length against the local done.json) before deciding.
  done_verified_present
  local dvp=$?
  if [ "$dvp" = "0" ]; then
    echo "[train] done marker verified present by HEAD after ambiguous PUT response; treating as success, failed NOT written"
    return 0
  fi
  if [ "$dvp" = "2" ]; then
    echo "[train] ERROR done marker upload failed and its remote existence is UNKNOWN; attempting failed marker"
    upload_log || true
    upload_failed_marker "done marker upload failed (existence unknown)" || true
    return 1
  fi
  echo "[train] ERROR done marker upload failed (HEAD confirms absence)"
  upload_log || true
  upload_failed_marker "done marker upload failed" || true
  return 1
}

# run_ema <char>: Post-Hoc EMA for one character (finding 6). On
# success appends "<char>-ema.safetensors" to EMA_OK_FILES. On ANY
# failure removes a possibly-partial EMA file and leaves EMA_OK_FILES
# untouched, so the strict check then requires only the raw set.
# EMA_TOOL_OVERRIDE exists for proof S8 (a stub that really fails).
run_ema() {
  local char="$1"
  local ema_tool="${EMA_TOOL_OVERRIDE:-/opt/train/sd-scripts/networks/lora_post_hoc_ema.py}"
  if [ ! -f "$ema_tool" ] && [ -z "${EMA_TOOL_OVERRIDE:-}" ]; then
    echo "[train] NOTE: lora_post_hoc_ema.py not found in pinned sd-scripts; raw epoch checkpoints kept"
    return 0
  fi
  local ckpts=()
  mapfile -t ckpts < <(ls -tr "$WORK/outputs/${char}"-*.safetensors "$WORK/outputs/${char}.safetensors" 2>/dev/null | grep -v -- "-ema" || true)
  if [ "${#ckpts[@]}" -lt 2 ]; then
    echo "[train] NOTE: fewer than 2 checkpoints for $char; EMA skipped"
    return 0
  fi
  echo "[train] Post-Hoc EMA for $char: ${#ckpts[@]} checkpoints -> ${char}-ema.safetensors"
  # 6th fix: EMA is bounded by the remaining time minus the recovery
  # reserve, so it can never eat the upload window.
  local ema_budget=$(( $(remaining_sec) - EVAC_RESERVE_SEC ))
  if [ "$ema_budget" -le 0 ]; then
    echo "[train] WARNING Post-Hoc EMA skipped for $char: no time beyond recovery reserve"
    return 0
  fi
  # 7th fix (finding D): second, launch-time re-check of the budget
  # (the first check above was before checkpoint enumeration; time
  # may have moved). Never launch with a non-positive budget.
  ema_budget=$(( $(remaining_sec) - EVAC_RESERVE_SEC ))
  if [ "$ema_budget" -le 0 ]; then
    echo "[train] WARNING Post-Hoc EMA skipped for $char at launch-time re-check: no time beyond recovery reserve"
    return 0
  fi
  if timeout "$ema_budget" python3 "$ema_tool" --output_file "$WORK/outputs/${char}-ema.safetensors" "${ckpts[@]}"; then
    echo "[train] Post-Hoc EMA ok for $char (size=$(stat -c %s "$WORK/outputs/${char}-ema.safetensors" 2>/dev/null || echo '?'))"
    EMA_OK_FILES="${EMA_OK_FILES} ${char}-ema.safetensors"
  else
    echo "[train] WARNING Post-Hoc EMA failed for $char; removing partial EMA file, raw checkpoints kept"
    rm -f "$WORK/outputs/${char}-ema.safetensors"
  fi
  return 0
}

# --- proof suite v3 -------------------------------------------------------
# PROOF_MODE=suite runs scenarios S1..S8 in ONE container against
# per-scenario presigned URL sets S1_* .. S8_* minted by the runner.
# Dummy checkpoints carry the real expected names (26 files).
gen_dummies() { # [count_limit]
  rm -f "$WORK/outputs"/*.safetensors
  local mb="${PROOF_FILE_MB:-20}" name limit="${1:-0}" count=0
  python3 -c '
import json, os, sys
names = json.loads(os.environ.get("EXPECTED_FILES_JSON") or "[]") + json.loads(os.environ.get("EXPECTED_OPTIONAL_JSON") or "[]")
sys.stdout.write("\n".join(names) + "\n")
' | while IFS= read -r name || [ -n "$name" ]; do
    [ -n "$name" ] || continue
    count=$((count + 1))
    if [ "$limit" -gt 0 ] && [ "$count" -gt "$limit" ]; then
      echo "[train] PROOF dummy skipped beyond limit $limit: $name"
      continue
    fi
    dd if=/dev/urandom of="$WORK/outputs/$name" bs=1M count="$mb" status=none || return 1
    echo "[train] PROOF dummy created $name (${mb} MiB)"
  done
}

load_scenario_env() { # n
  local n="$1" p="S${1}_"
  OUT_TAR_URL=$(printenv "${p}TAR_URL" || true)
  OUT_TAR_HEAD_URL=$(printenv "${p}TAR_HEAD_URL" || true)
  MANIFEST_URL=$(printenv "${p}MANIFEST_URL" || true)
  MANIFEST_HEAD_URL=$(printenv "${p}MANIFEST_HEAD_URL" || true)
  SALVAGE_MANIFEST_URL=$(printenv "${p}SALVAGE_MANIFEST_URL" || true)
  OUT_FILE_URLS_JSON=$(printenv "${p}FILE_URLS_JSON" || true)
  OUT_FILE_HEAD_URLS_JSON=$(printenv "${p}FILE_HEAD_URLS_JSON" || true)
  DONE_URL=$(printenv "${p}DONE_URL" || true)
  FAILED_URL=$(printenv "${p}FAILED_URL" || true)
  DONE_HEAD_URL=$(printenv "${p}DONE_HEAD_URL" || true)
  FAILED_HEAD_URL=$(printenv "${p}FAILED_HEAD_URL" || true)
  export OUT_TAR_URL OUT_TAR_HEAD_URL MANIFEST_URL MANIFEST_HEAD_URL SALVAGE_MANIFEST_URL OUT_FILE_URLS_JSON OUT_FILE_HEAD_URLS_JSON DONE_URL FAILED_URL DONE_HEAD_URL FAILED_HEAD_URL
  local exp opt
  exp=$(printenv "${p}EXPECTED_FILES_JSON" || true)
  opt=$(printenv "${p}EXPECTED_OPTIONAL_JSON" || true)
  # 7th fix (finding F): NO silent carryover of the expected set.
  # The suite-wide defaults are captured ONCE, before the first
  # scenario load mutates them. Each scenario then gets either its
  # own explicit set or the captured suite-wide set -- assigned
  # explicitly every time. If neither exists, that is a
  # specification error: flag it (the suite will fail) and set an
  # empty mandatory set instead of inheriting a previous scenario's.
  if [ -z "${SUITE_EXPECTED_FILES_JSON+x}" ]; then
    SUITE_EXPECTED_FILES_JSON="${EXPECTED_FILES_JSON:-}"
    SUITE_EXPECTED_OPTIONAL_JSON="${EXPECTED_OPTIONAL_JSON:-}"
    export SUITE_EXPECTED_FILES_JSON SUITE_EXPECTED_OPTIONAL_JSON
  fi
  if [ -n "$exp" ]; then
    EXPECTED_FILES_JSON="$exp"
  elif [ -n "$SUITE_EXPECTED_FILES_JSON" ]; then
    EXPECTED_FILES_JSON="$SUITE_EXPECTED_FILES_JSON"
  else
    echo "[train] ERROR scenario S${n}: no expected-files specification (neither S${n}_EXPECTED_FILES_JSON nor suite-wide EXPECTED_FILES_JSON); failing this scenario instead of inheriting a previous set"
    SCENARIO_ENV_ERROR=1
    export SCENARIO_ENV_ERROR
    EXPECTED_FILES_JSON="[]"
  fi
  export EXPECTED_FILES_JSON
  if [ -n "$opt" ]; then
    EXPECTED_OPTIONAL_JSON="$opt"
  elif [ -n "$SUITE_EXPECTED_OPTIONAL_JSON" ]; then
    EXPECTED_OPTIONAL_JSON="$SUITE_EXPECTED_OPTIONAL_JSON"
  else
    EXPECTED_OPTIONAL_JSON="[]"
  fi
  export EXPECTED_OPTIONAL_JSON
  EMA_OK_FILES=""
  export EMA_OK_FILES
  TAR_RLIMIT_BYTES=""
  export TAR_RLIMIT_BYTES
}

run_scenario() { # n  expect_success(0/1)
  local n="$1" expect="$2"
  load_scenario_env "$n"
  echo "[train] PROOF scenario S${n} start (expect_success=${expect})"
  local got=1
  if upload_outputs; then
    if write_done; then got=0; else got=1; fi
  else
    # 6th fix: a failed-marker failure is a scenario failure, never
    # masked with || true.
    if ! upload_failed_marker "proof scenario S${n} outputs upload"; then
      echo "[train] PROOF scenario S${n} outcome MISMATCH (failed marker could not be raised)"
      return 1
    fi
    got=1
  fi
  if [ "$got" = "$([ "$expect" = "1" ] && echo 0 || echo 1)" ]; then
    echo "[train] PROOF scenario S${n} outcome MATCHES expectation (success=$([ "$got" = "0" ] && echo yes || echo no))"
    return 0
  fi
  echo "[train] PROOF scenario S${n} outcome MISMATCH (got success=$([ "$got" = "0" ] && echo yes || echo no), expect_success=${expect})"
  return 1
}

proof_suite() {
  local suite_ok=0
  # S1: normal per-file path at the larger S1 size (PROOF_FILE_MB_S1).
  # 6th fix: the scenario env is loaded BEFORE dummy generation, so
  # the dummies are built from S1's own expected set (previously the
  # generation ran on whatever env the previous stage left behind).
  load_scenario_env 1
  local saved_mb="${PROOF_FILE_MB:-20}"
  PROOF_FILE_MB="${PROOF_FILE_MB_S1:-$saved_mb}"
  gen_dummies || { upload_log || true; exit 31; }
  PROOF_FILE_MB="$saved_mb"
  run_scenario 1 1 || suite_ok=1
  # S2: REAL per-file PUT failure -- one file's PUT URL is replaced
  # with a refused local endpoint, so that file's PUT really fails
  # and retries. 6th fix: the tar route was REMOVED, so there is no
  # rescue left: upload_outputs MUST fail, done must NOT be written
  # and the failed marker must land.
  load_scenario_env 2
  gen_dummies || { upload_log || true; exit 31; }
  OUT_FILE_URLS_JSON=$(python3 -c '
import json, os
m = json.loads(os.environ.get("OUT_FILE_URLS_JSON") or "{}")
m["char1-000001.safetensors"] = "http://127.0.0.1:9/blackhole/char1-000001.safetensors"
print(json.dumps(m))
')
  export OUT_FILE_URLS_JSON
  echo "[train] PROOF scenario S2 start (expect_success=0, real refused per-file PUT, no tar rescue)"
  if upload_outputs; then
    echo "[train] PROOF scenario S2 outcome MISMATCH (upload succeeded despite a refused per-file PUT; tar rescue must not exist)"
    suite_ok=1
  elif ! upload_failed_marker "proof scenario S2 outputs upload"; then
    echo "[train] PROOF scenario S2 outcome MISMATCH (failed marker could not be raised)"
    suite_ok=1
  else
    echo "[train] PROOF scenario S2 outcome MATCHES expectation (success=no)"
  fi
  # S3: REAL per-file PUT failure on a fresh set (same injection as
  # S2 but through run_scenario bookkeeping). Expectation: NO done,
  # failed only.
  load_scenario_env 3
  gen_dummies || { upload_log || true; exit 31; }
  OUT_FILE_URLS_JSON=$(python3 -c '
import json, os
m = json.loads(os.environ.get("OUT_FILE_URLS_JSON") or "{}")
m["char1-000001.safetensors"] = "http://127.0.0.1:9/blackhole/char1-000001.safetensors"
print(json.dumps(m))
')
  export OUT_FILE_URLS_JSON
  echo "[train] PROOF scenario S3 start (expect_success=0, real refused per-file PUT)"
  if upload_outputs; then
    echo "[train] PROOF scenario S3 outcome MISMATCH (upload unexpectedly succeeded with a refused per-file PUT)"
    suite_ok=1
  elif ! upload_failed_marker "proof scenario S3 outputs upload"; then
    echo "[train] PROOF scenario S3 outcome MISMATCH (failed marker could not be raised)"
    suite_ok=1
  else
    echo "[train] PROOF scenario S3 outcome MATCHES expectation (success=no)"
  fi
  # S4: PARTIAL salvage -- only 10 of 26 checkpoints exist (training
  # interrupted). salvage must upload those 10, failed must be raised,
  # done must NOT be written.
  load_scenario_env 4
  gen_dummies 10 || { upload_log || true; exit 31; }
  echo "[train] PROOF scenario S4 start (expect_success=0, partial salvage of existing files)"
  if salvage_outputs; then
    echo "[train] PROOF scenario S4 salvage uploaded the existing partial set"
  else
    echo "[train] PROOF scenario S4 outcome MISMATCH (salvage of existing files failed)"
    suite_ok=1
  fi
  if ! upload_failed_marker "proof scenario S4 partial training"; then
    echo "[train] PROOF scenario S4 outcome MISMATCH (failed marker could not be raised)"
    suite_ok=1
  fi
  echo "[train] PROOF scenario S4 outcome MATCHES expectation (success=no)"
  # S5: no outputs at all (training-failure equivalent) -> failed only.
  rm -f "$WORK/outputs"/*.safetensors
  run_scenario 5 0 || suite_ok=1
  # S6: checksum mandatory -- a REAL local HTTP stub returns 200 with
  # (a) no ETag and (b) a wrong ETag. upload_one must reject both.
  load_scenario_env 6
  echo "[train] PROOF scenario S6 start (expect_success=0, real etag stub: missing/wrong/embedded-quote rejected, correct accepted)"
  if proof_etag_stub; then
    echo "[train] PROOF scenario S6 outcome MATCHES expectation (success=no)"
  else
    echo "[train] PROOF scenario S6 outcome MISMATCH (ETag-less or wrong-ETag upload was accepted)"
    suite_ok=1
  fi
  if ! upload_failed_marker "proof scenario S6 etag rejection verified"; then
    echo "[train] PROOF scenario S6 outcome MISMATCH (failed marker could not be raised)"
    suite_ok=1
  fi
  # S7: deadline pressure -- remaining time inside the BULK margin but
  # outside the NOTIFY margin. Bulk upload must be refused, yet the
  # failed notification must still land via the notify budget.
  load_scenario_env 7
  gen_dummies || { upload_log || true; exit 31; }
  echo "[train] PROOF scenario S7 start (expect_success=0, near-expiry deadline)"
  (
    URL_EXPIRES_AT=$(( $(date +%s) + TIME_MARGIN_SEC - 60 ))
    export URL_EXPIRES_AT
    if upload_outputs; then
      echo "[train] PROOF S7 inner: bulk upload unexpectedly succeeded under deadline pressure"
      exit 1
    fi
    echo "[train] PROOF S7 inner: bulk upload refused under deadline pressure (expected)"
    upload_failed_marker "proof scenario S7 deadline pressure" || exit 1
    echo "[train] PROOF S7 inner: failed notification landed via notify budget"
    exit 0
  ) && echo "[train] PROOF scenario S7 outcome MATCHES expectation (success=no)" || { echo "[train] PROOF scenario S7 outcome MISMATCH"; suite_ok=1; }
  # S8: EMA failure -- a stub EMA tool that really exits 1 after
  # writing a partial file. run_ema must drop the partial, keep
  # EMA_OK_FILES empty, and the raw-complete (24) upload must succeed
  # with done. Scenario env carries EXPECTED=24 raw, OPTIONAL=2 EMA.
  load_scenario_env 8
  gen_dummies || { upload_log || true; exit 31; }
  rm -f "$WORK/outputs"/*-ema.safetensors
  rm -f "$WORK/ema_stub_invoked"
  cat > "$WORK/ema_stub.py" <<'PYEOF'
import sys
args = sys.argv[1:]
out = args[args.index("--output_file") + 1] if "--output_file" in args else None
if out:
    with open(out, "wb") as f:
        f.write(b"\0" * 65536)
# 6th fix: prove the stub (and therefore run_ema's failure handling)
# actually ran -- a scenario that never invokes the stub must fail.
with open("/workspace/train/ema_stub_invoked", "a") as f:
    f.write("invoked\n")
sys.stderr.write("stub ema: wrote partial file, now failing\n")
sys.exit(1)
PYEOF
  echo "[train] PROOF scenario S8 start (expect_success=1, EMA failure tolerated with raw set)"
  EMA_TOOL_OVERRIDE="$WORK/ema_stub.py"
  export EMA_TOOL_OVERRIDE
  run_ema char1
  run_ema char2
  EMA_TOOL_OVERRIDE=""
  export EMA_TOOL_OVERRIDE
  if [ ! -f "$WORK/ema_stub_invoked" ]; then
    echo "[train] PROOF scenario S8 outcome MISMATCH (EMA stub was never invoked; run_ema failure path not exercised)"
    suite_ok=1
  elif [ -n "$EMA_OK_FILES" ]; then
    echo "[train] PROOF scenario S8 outcome MISMATCH (EMA_OK_FILES not empty after failed EMA: $EMA_OK_FILES)"
    suite_ok=1
  elif [ -e "$WORK/outputs/char1-ema.safetensors" ] || [ -e "$WORK/outputs/char2-ema.safetensors" ]; then
    echo "[train] PROOF scenario S8 outcome MISMATCH (partial EMA file survived a failed EMA run)"
    suite_ok=1
  elif upload_outputs && write_done; then
    echo "[train] PROOF S8: run_ema failure path exercised (stub invoked, partial removed, EMA_OK_FILES empty)"
    echo "[train] PROOF scenario S8 outcome MATCHES expectation (success=yes)"
  else
    if ! upload_failed_marker "proof scenario S8 outputs upload"; then
      echo "[train] PROOF scenario S8 outcome MISMATCH (failed marker could not be raised)"
    else
      echo "[train] PROOF scenario S8 outcome MISMATCH (raw-complete upload after EMA failure did not succeed)"
    fi
    suite_ok=1
  fi
  if [ "${SCENARIO_ENV_ERROR:-0}" = "1" ]; then
    echo "[train] PROOF suite: at least one scenario had NO expected-files specification (finding F); suite fails"
    suite_ok=1
  fi
  upload_log || true
  echo "[train] PROOF suite finished suite_ok=$([ "$suite_ok" = "0" ] && echo yes || echo no) $(date -u +%FT%TZ)"
  exit "$suite_ok"
}

# proof_etag_stub: local HTTP stub on 127.0.0.1:18099. The stub
# selects its behaviour by URL path and computes the REAL MD5 of the
# received body: /noetag -> 200 with no ETag; /badetag -> 200 with a
# wrong ETag; /quoted -> 200 with the correct MD5 but an EXTRA quote
# embedded in the middle (the old tr -d '"' would have stripped it
# and accepted; strict validation must reject); /good -> 200 with
# the correct ETag (control case: upload_one MUST accept, logged
# with the etag-control marker). Returns 0 only when the three bad
# shapes are rejected AND the control is accepted.
proof_etag_stub() {
  local stub_log="$WORK/logs/etag-stub.log"
  # One attempt per case: the stub serves exactly 4 requests, and a
  # retry would consume another case's response slot.
  local saved_retries="$UPLOAD_RETRIES"
  UPLOAD_RETRIES=1
  python3 - >"$stub_log" 2>&1 <<'PYEOF' &
import hashlib, http.server
class H(http.server.BaseHTTPRequestHandler):
    def do_PUT(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = b""
        while n > 0:
            chunk = self.rfile.read(min(n, 65536))
            if not chunk:
                break
            body += chunk
            n -= len(chunk)
        md5 = hashlib.md5(body).hexdigest()
        self.send_response(200)
        if self.path.startswith("/badetag"):
            self.send_header("ETag", '"00000000000000000000000000000000"')
        elif self.path.startswith("/quoted"):
            self.send_header("ETag", '"' + md5[:16] + '"' + md5[16:] + '"')
        elif self.path.startswith("/good"):
            self.send_header("ETag", '"' + md5 + '"')
        self.send_header("Content-Length", "0")
        self.end_headers()
    def log_message(self, *a):
        pass
srv = http.server.HTTPServer(("127.0.0.1", 18099), H)
for _ in range(4):
    srv.handle_request()
PYEOF
  local stub_pid=$!
  sleep 1
  local f="$WORK/outputs/etag-probe.bin"
  dd if=/dev/urandom of="$f" bs=1024 count=256 status=none
  local ok=0
  if upload_one "$f" "http://127.0.0.1:18099/noetag"; then
    echo "[train] PROOF S6: ETag-less 200 was ACCEPTED (must be rejected)"
    ok=1
  else
    echo "[train] PROOF S6: ETag-less 200 correctly rejected (reason: etag missing)"
  fi
  if upload_one "$f" "http://127.0.0.1:18099/badetag"; then
    echo "[train] PROOF S6: wrong-ETag 200 was ACCEPTED (must be rejected)"
    ok=1
  else
    echo "[train] PROOF S6: wrong-ETag 200 correctly rejected (reason: etag mismatch)"
  fi
  if upload_one "$f" "http://127.0.0.1:18099/quoted"; then
    echo "[train] PROOF S6: embedded-quote ETag was ACCEPTED (must be rejected)"
    ok=1
  else
    echo "[train] PROOF S6: embedded-quote ETag correctly rejected (reason: etag invalid format)"
  fi
  if upload_one "$f" "http://127.0.0.1:18099/good"; then
    echo "[train] PROOF S6 etag-control: correct-ETag upload accepted as expected"
  else
    echo "[train] PROOF S6 etag-control FAILED: correct-ETag upload was rejected"
    ok=1
  fi
  wait "$stub_pid" 2>/dev/null || true
  UPLOAD_RETRIES="$saved_retries"
  rm -f "$f"
  return "$ok"
}

# proof_prodscale: production-scale recovery through the PRIMARY
# per-file route. 26 dummies of PROOF_PROD_MB MiB each (default 435
# MiB = 456,130,560 bytes, the production plan size per file; total
# 11,859,394,560 bytes ~ 11.9GB). Success requires upload_outputs
# (manifest + every per-file ETag/HEAD verification) and done.
# proof_smoke (0.2.0 rebuild): the small end-to-end smoke of the NEW
# production route. Generates one small dummy per character and uploads
# each character's file IMMEDIATELY (upload_char_now), then publishes
# the manifest and done. No dataset, no base model, no training.
proof_smoke() {
  EXPECTED_FILES_JSON='["char1-000001.safetensors", "char2-000001.safetensors"]'
  EXPECTED_OPTIONAL_JSON='[]'
  export EXPECTED_FILES_JSON EXPECTED_OPTIONAL_JSON
  local size_mb="${SMOKE_FILE_MB:-2}"
  echo "[train] SMOKE start: per-char incremental upload, ${size_mb} MiB per char"
  local char
  for char in char1 char2; do
    dd if=/dev/urandom of="$WORK/outputs/${char}-000001.safetensors" bs=1M count="$size_mb" status=none \
      || { upload_log || true; upload_failed_marker "smoke dummy generation" || true; exit 31; }
    echo "[train] SMOKE dummy ${char}: sha256=$(sha256sum "$WORK/outputs/${char}-000001.safetensors" | cut -d' ' -f1)"
    upload_char_now "$char" || { upload_log || true; upload_failed_marker "smoke incremental upload $char" || true; exit 33; }
  done
  if upload_outputs; then
    upload_log || true
    write_done || exit 32
    echo "[train] SMOKE done $(date -u +%FT%TZ)"
    exit 0
  fi
  upload_log || true
  upload_failed_marker "smoke outputs upload" || true
  echo "[train] SMOKE FAILED: outputs upload not verified"
  exit 33
}

proof_prodscale() {
  local saved_mb="${PROOF_FILE_MB:-20}"
  PROOF_FILE_MB="${PROOF_PROD_MB:-435}"
  export PROOF_FILE_MB
  echo "[train] PROOF prodscale start: 26 files x ${PROOF_FILE_MB} MiB via per-file PRIMARY route"
  gen_dummies || { upload_log || true; upload_failed_marker "prodscale dummy generation" || true; exit 31; }
  PROOF_FILE_MB="$saved_mb"
  export PROOF_FILE_MB
  if upload_outputs; then
    upload_log || true
    write_done || exit 32
    echo "[train] PROOF prodscale done $(date -u +%FT%TZ)"
    exit 0
  fi
  upload_log || true
  upload_failed_marker "prodscale outputs upload" || true
  echo "[train] PROOF prodscale FAILED: outputs upload not verified"
  exit 33
}

proof_single() {
  # Legacy single-file proof: the expected set is the dummy itself.
  EXPECTED_FILES_JSON='["proof-dummy.safetensors"]'
  EXPECTED_OPTIONAL_JSON='[]'
  export EXPECTED_FILES_JSON EXPECTED_OPTIONAL_JSON
  local size_mb="${PROOF_SIZE_MB:-300}"
  echo "[train] PROOF upload_large size_mb=${size_mb}"
  dd if=/dev/urandom of="$WORK/outputs/proof-dummy.safetensors" bs=1M count="$size_mb" status=none \
    || { upload_log || true; upload_failed_marker "proof dd" || true; exit 31; }
  echo "[train] PROOF dummy sha256=$(sha256sum "$WORK/outputs/proof-dummy.safetensors" | cut -d' ' -f1)"
  if upload_outputs; then
    upload_log || true
    write_done || exit 32
    echo "[train] proof done $(date -u +%FT%TZ)"
    exit 0
  fi
  upload_log || true
  upload_failed_marker "proof outputs upload" || true
  echo "[train] proof FAILED: outputs upload not verified"
  exit 33
}

main() {
  mkdir -p "$WORK"/{inputs,outputs,logs}
  exec > >(tee -a "$LOG") 2>&1
  echo "[train] start $(date -u +%FT%TZ) run=${RUN_ID:-unknown} remaining_sec=$(remaining_sec) billing_remaining_sec=$(billing_remaining_sec) billing_deadline=${BILLING_DEADLINE_EPOCH} url_expires=${URL_EXPIRES_AT} evac_reserve=${EVAC_RESERVE_SEC} budget_total=${DEFAULT_TOTAL_BUDGET_SEC} recovery_reserve=${RECOVERY_RESERVE_SEC}"
  trap 'on_signal TERM' TERM
  trap 'on_signal INT' INT
  trap 'on_signal HUP' HUP
  if [ "${URL_EXPIRES_INVALID:-0}" = "1" ]; then
    # 7th fix (finding C): fail-closed -- an unparseable/negative
    # expiry means NO budget; do not let any stage proceed on a
    # fabricated budget. fail() still attempts the failed marker.
    fail "URL_EXPIRES_AT invalid (fail-closed)" 26
  fi
  # Required-env validation (finding 2/4 of the 2nd review): there is
  # NO silent exit. A missing log URL is reported and the failed
  # marker is still attempted; missing DONE/FAILED aborts only after
  # the failed marker attempt. In suite mode the per-scenario URLs
  # replace the top-level DONE/FAILED, so only the log URL is checked
  # (and even then the suite continues: per-scenario markers exist).
  if [ -z "${OUT_LOG_URL:-}" ] && [ "${PROOF_MODE:-}" != "suite" ]; then
    # 6th fix: a missing OUT_LOG_URL is a hard error outside suite
    # mode -- the old code only logged and continued, so a run could
    # proceed with no way to report itself. The failed marker is
    # attempted BEFORE exiting.
    echo "[train] ERROR OUT_LOG_URL unset; aborting after failed-marker attempt"
    upload_failed_marker "OUT_LOG_URL unset" || true
    exit 41
  fi
  if [ -z "${OUT_LOG_URL:-}" ]; then
    echo "[train] ERROR OUT_LOG_URL unset; log upload impossible (suite mode: per-scenario markers still land)"
  fi
  if [ "${PROOF_MODE:-}" != "suite" ]; then
    if [ -z "${DONE_URL:-}" ] || [ -z "${FAILED_URL:-}" ]; then
      echo "[train] ERROR DONE_URL/FAILED_URL unset; aborting after failed-marker attempt"
      upload_failed_marker "required env unset" || true
      exit 41
    fi
  fi
  nvidia-smi || echo "[train] WARNING: nvidia-smi failed"
  if [ "${PROOF_MODE:-}" = "smoke" ]; then
    proof_smoke
  fi
  if [ "${PROOF_MODE:-}" = "suite" ]; then
    proof_suite
  fi
  if [ "${PROOF_MODE:-}" = "upload_large" ]; then
    proof_single
  fi
  if [ "${PROOF_MODE:-}" = "prodscale" ]; then
    proof_prodscale
  fi
  python3 -c "import torch; print('[train] torch', torch.__version__, 'cuda_available', torch.cuda.is_available())" \
    || fail "torch init" 3

  # [0.4.0] Single-char mode (SINGLE_CHAR_ID set): fail-closed
  # validation BEFORE anything is fetched or trained. When
  # SINGLE_CHAR_ID is unset this whole block is skipped and the
  # legacy two-character path below runs unchanged.
  if [ -n "${SINGLE_CHAR_ID:-}" ]; then
    echo "[train] entrypoint_version=0.4.0 single_char_id=$SINGLE_CHAR_ID image_digest=${IMAGE_DIGEST:-unset}"
    case "$SINGLE_CHAR_ID" in
      *[!a-z0-9]*|'')
        echo "[train] ERROR SINGLE_CHAR_ID must be lowercase alnum: $SINGLE_CHAR_ID"
        upload_failed_marker "bad SINGLE_CHAR_ID" || true
        exit 41 ;;
    esac
    if [ -n "${INPUT_CHAR1_URL:-}" ] || [ -n "${INPUT_CHAR2_URL:-}" ]; then
      echo "[train] ERROR INPUT_CHAR1_URL/INPUT_CHAR2_URL set together with SINGLE_CHAR_ID"
      upload_failed_marker "conflicting char inputs" || true
      exit 41
    fi
    sc_upper=$(printf '%s' "$SINGLE_CHAR_ID" | tr '[:lower:]' '[:upper:]')
    sc_ds_var="INPUT_${sc_upper}_URL"
    sc_missing=""
    eval "sc_ds_url=\${$sc_ds_var:-}"
    [ -n "$sc_ds_url" ] || sc_missing="$sc_missing $sc_ds_var"
    [ -n "${EXPECTED_BASE_SHA256:-}" ] || sc_missing="$sc_missing EXPECTED_BASE_SHA256"
    [ -n "${ENV_GIVEN_DEFAULT_TOTAL_BUDGET_SEC:-}" ] || sc_missing="$sc_missing DEFAULT_TOTAL_BUDGET_SEC"
    [ -n "${ENV_GIVEN_BILLING_DEADLINE_EPOCH:-}" ] || sc_missing="$sc_missing BILLING_DEADLINE_EPOCH"
    [ -n "${STARTED_HEAD_URL:-}" ] || sc_missing="$sc_missing STARTED_HEAD_URL"
    [ -n "${STARTED_PUT_URL:-}" ] || sc_missing="$sc_missing STARTED_PUT_URL"
    if [ -n "$sc_missing" ]; then
      echo "[train] ERROR single-char mode missing required env:$sc_missing"
      upload_failed_marker "single-char required env missing" || true
      exit 41
    fi
    # Restart detection: if the started marker already exists, a
    # previous container already began this run (e.g. Salad moved the
    # workload to another machine). NEVER retrain from scratch: fail
    # (fail() still salvages whatever the previous container uploaded).
    sc_started_code=$(head_status "$STARTED_HEAD_URL")
    if [ "$sc_started_code" = "200" ]; then
      fail "single-char run already started (restart detected); refusing to retrain" 19
    fi
    if [ "$sc_started_code" != "404" ]; then
      fail "single-char started-marker check inconclusive (HTTP $sc_started_code); fail-closed" 19
    fi
    mkdir -p "$WORK/inputs"
    printf '{"run_id":"%s","single_char_id":"%s","started_at":"%s"}\n' \
      "${RUN_ID:-unknown}" "$SINGLE_CHAR_ID" "$(date -u +%FT%TZ)" > "$WORK/inputs/started.json"
    upload_one "$WORK/inputs/started.json" "$STARTED_PUT_URL" \
      || fail "single-char started marker upload" 19
    echo "[train] single-char started marker written"
  fi

  # --- inputs -------------------------------------------------------------
  if [ -n "${SINGLE_CHAR_ID:-}" ]; then
    # [0.4.0] single-char inputs: base (with sha256 verification) and
    # ONLY this character's dataset. The toml is used verbatim: the
    # entrypoint never writes or regenerates it, and image_dir must
    # point at this character's data dir.
    fetch "${INPUT_BASE_URL:-}" "$WORK/inputs/base.safetensors" || fail "base model fetch" 10
    sc_base_sha=$(sha256sum "$WORK/inputs/base.safetensors" | cut -d' ' -f1)
    echo "[train] base_sha256=$sc_base_sha"
    if [ "$sc_base_sha" != "$EXPECTED_BASE_SHA256" ]; then
      fail "base sha256 mismatch (got $sc_base_sha)" 17
    fi
    fetch "$sc_ds_url" "$WORK/inputs/$SINGLE_CHAR_ID.tar.gz" || fail "single dataset fetch" 11
    mkdir -p "$WORK/data/$SINGLE_CHAR_ID"
    tar -xzf "$WORK/inputs/$SINGLE_CHAR_ID.tar.gz" -C "$WORK/data/$SINGLE_CHAR_ID" || fail "single untar" 14
    cp "$WORK/data/$SINGLE_CHAR_ID/dataset.toml" "$WORK/data/${SINGLE_CHAR_ID}_dataset.toml" || fail "single dataset toml" 16
    grep -q "image_dir = \"/workspace/train/data/$SINGLE_CHAR_ID\"" "$WORK/data/${SINGLE_CHAR_ID}_dataset.toml" \
      || fail "dataset toml image_dir mismatch for $SINGLE_CHAR_ID" 18
  else
  fetch "${INPUT_BASE_URL:-}"    "$WORK/inputs/base.safetensors"          || fail "base model fetch" 10
  fetch "${INPUT_CHAR1_URL:-}"   "$WORK/inputs/char1.tar.gz"              || fail "char1 dataset fetch" 11
  fetch "${INPUT_CHAR2_URL:-}"  "$WORK/inputs/char2.tar.gz"             || fail "char2 dataset fetch" 12
  mkdir -p "$WORK/data/char1" "$WORK/data/char2"
  tar -xzf "$WORK/inputs/char1.tar.gz"  -C "$WORK/data/char1"        || fail "char1 untar" 14
  tar -xzf "$WORK/inputs/char2.tar.gz" -C "$WORK/data/char2"       || fail "char2 untar" 15
  for c in char1 char2; do
    cp "$WORK/data/$c/dataset.toml" "$WORK/data/${c}_dataset.toml"   || fail "$c dataset toml" 16
  done
  fi

  # --- per-character training (PHASE5-PLAN section 2.2) -------------------
  train_char() { # char trigger
    local char="$1"
    local dcfg="$WORK/data/${char}_dataset.toml"
    echo "[train] === $char ==="
    cd /opt/train/sd-scripts || return 20
    # 7th fix (finding D): training itself now has a hard time cap --
    # remaining time minus the recovery reserve -- enforced by
    # `timeout` (124 on expiry). Previously a character that passed
    # the start gate by a hair could eat the entire recovery window.
    # The run is also launched in the BACKGROUND and awaited with
    # `wait`: bash defers a trapped signal until a foreground
    # pipeline finishes, so a TERM during training used to end the
    # run with NO marker at all; `wait` returns immediately on a
    # trapped signal and lets on_signal run (raise failed, salvage).
    local train_budget=$(( $(remaining_sec) - EVAC_RESERVE_SEC - EMA_RESERVE_SEC ))
    if [ "$train_budget" -le 0 ]; then
      echo "[train] ERROR no training budget beyond evac+EMA reserves for $char"
      return 25
    fi
    echo "[train] $char training budget=${train_budget}s (timeout-enforced, background+wait)"
    timeout --signal=TERM --kill-after=30 "$train_budget" \
      accelerate launch sdxl_train_network.py \
      --pretrained_model_name_or_path="$WORK/inputs/base.safetensors" \
      --dataset_config="$dcfg" \
      --output_dir="$WORK/outputs" \
      --output_name="$char" \
      --network_module="networks.lora" \
      --network_dim=32 --network_alpha=16 \
      --learning_rate=1e-4 \
      --optimizer_type="adamw8bit" \
      --lr_scheduler="cosine" --lr_warmup_steps=100 \
      --max_train_epochs=12 --save_every_n_epochs=1 \
      --train_batch_size=1 --gradient_checkpointing \
      --mixed_precision="bf16" --cache_latents --cache_latents_to_disk \
      --enable_bucket --min_bucket_reso=256 --max_bucket_reso=2048 \
      --resolution="1024,1024" --seed=42 \
      > "$WORK/logs/train-$char.log" 2>&1 &
    local tpid=$!
    wait "$tpid"
    local trc=$?
    # Fold the per-char log into the main log (which upload_log
    # ships), as the old tee pipeline did inline.
    cat "$WORK/logs/train-$char.log" 2>/dev/null || true
    if [ "$trc" -eq 124 ]; then
      echo "[train] ERROR $char training hit its time budget (${train_budget}s); treated as failure"
    fi
    return "$trc"
  }
  if [ -n "${SINGLE_CHAR_ID:-}" ]; then
    # [0.4.0] single-char training sequence: train ONLY this character
    # (same per-character pipeline as the legacy path: train -> raw
    # evacuation -> EMA -> incremental upload). The partner is never
    # fetched, trained or uploaded in this mode.
    if [ "$(remaining_sec)" -le "$RECOVERY_RESERVE_SEC" ]; then
      fail "time budget: recovery reserve reached before single-char training" 25
    fi
    train_char "$SINGLE_CHAR_ID" "$SINGLE_CHAR_ID" || fail "single-char training" 21
    upload_char_now "$SINGLE_CHAR_ID" || fail "single-char raw evacuation (pre-EMA)" 27
    if [ "$(remaining_sec)" -gt "$RECOVERY_RESERVE_SEC" ]; then
      run_ema "$SINGLE_CHAR_ID"
    else
      echo "[train] NOTE: recovery reserve reached; EMA skipped for $SINGLE_CHAR_ID, raw checkpoints kept"
    fi
    export EMA_OK_FILES
    upload_char_now "$SINGLE_CHAR_ID" || fail "single-char incremental upload" 27
  else
  # Recovery reserve gate (finding 4): never START a character whose
  # training would eat the hash+tar+upload+notify reserve.
  if [ "$(remaining_sec)" -le "$RECOVERY_RESERVE_SEC" ]; then
    fail "time budget: recovery reserve reached before char1 training" 25
  fi
  # 0.2.0 rebuild: per-character pipeline. Each character is trained,
  # EMA-merged and uploaded IMMEDIATELY (upload_char_now) before the
  # next character starts, so a later failure can no longer take an
  # already-finished character's checkpoints with it. The final
  # upload_outputs pass below only re-verifies (HEAD) the files that
  # were uploaded incrementally and PUTs any remainder, then publishes
  # the manifest and done.
  train_char char1  char1_char  || fail "char1 training" 21
  # 0.2.1 fix F5: evacuate the RAW checkpoints BEFORE EMA, so a
  # later stage (EMA, or the billing-deadline stop) can never hold
  # the only copy of a finished character's raw outputs.
  upload_char_now char1 || fail "char1 raw evacuation (pre-EMA)" 27
  if [ "$(remaining_sec)" -gt "$RECOVERY_RESERVE_SEC" ]; then
    run_ema char1
  else
    echo "[train] NOTE: recovery reserve reached; EMA skipped for char1, raw checkpoints kept"
  fi
  export EMA_OK_FILES
  upload_char_now char1 || fail "char1 incremental upload" 27
  if [ "$(remaining_sec)" -le "$RECOVERY_RESERVE_SEC" ]; then
    fail "time budget: recovery reserve reached before char2 training" 25
  fi
  train_char char2 char2_char || fail "char2 training" 22
  # 0.2.1 fix F5: raw evacuation BEFORE EMA (same as char1 above).
  upload_char_now char2 || fail "char2 raw evacuation (pre-EMA)" 28
  if [ "$(remaining_sec)" -gt "$RECOVERY_RESERVE_SEC" ]; then
    run_ema char2
  else
    echo "[train] NOTE: recovery reserve reached; EMA skipped for char2, raw checkpoints kept"
  fi
  export EMA_OK_FILES
  upload_char_now char2 || fail "char2 incremental upload" 28
  fi

  # --- outputs: done ONLY after remote-verified upload ----------------------
  # 6th fix: the recovery deadline is ENFORCED in main -- if only the
  # failed-marker reserve remains, fail() (which attempts failed
  # first) runs instead of a doomed upload that would end unmarked.
  # 7th fix (finding D / round-4 finding 5 residual): the gate now
  # reserves the RECOVERY work itself (hashing + per-file upload +
  # HEAD verification + notify, RECOVERY_RESERVE_SEC), not merely
  # the failed-marker window -- previously a run could START the
  # recovery with far less time than the recovery itself needs.
  if [ "$(remaining_sec)" -le "$RECOVERY_RESERVE_SEC" ]; then
    fail "time budget: recovery deadline passed before outputs upload" 25
  fi
  if upload_outputs; then
    upload_log || true
    # 6th fix: a write_done failure goes through fail() so the failed
    # marker is attempted before exiting (was: unmarked exit 24).
    write_done || fail "done marker upload" 24
    echo "[train] done $(date -u +%FT%TZ)"
    exit 0
  fi
  echo "[train] ERROR outputs upload failed; done marker NOT written"
  fail "outputs upload" 23
}

# Library guard: sourcing this file (local unit tests) defines the
# functions without running main.
if [ "${BASH_SOURCE[0]:-$0}" = "$0" ]; then
  main "$@"
fi
