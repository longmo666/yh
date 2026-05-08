#!/usr/bin/env bash
set -euo pipefail

ACTION="${1:-status}"
LANES="${2:-${RPOW2_LANES:-2}}"
MINER="/root/rpow2_gpu.py"
FLEET_LOG="/root/rpow2_gpu_fleet.log"
PID_FILE="/root/rpow2_gpu_fleet.pids"
LEGACY_BASE="/root/rpow2_gpu"
PROFILE="${RPOW2_PROFILE:-fast}"
if [ "$ACTION" = "aggressive" ]; then
  ACTION="start"
  PROFILE="fast"
elif [ "$ACTION" = "restart-aggressive" ]; then
  ACTION="restart"
  PROFILE="fast"
elif [ "$ACTION" = "turbo" ]; then
  ACTION="start"
  PROFILE="turbo"
elif [ "$ACTION" = "restart-turbo" ]; then
  ACTION="restart"
  PROFILE="turbo"
elif [ "$ACTION" = "balanced" ]; then
  ACTION="start"
  PROFILE="balanced"
elif [ "$ACTION" = "restart-balanced" ]; then
  ACTION="restart"
  PROFILE="balanced"
fi

if [ "$PROFILE" = "turbo" ]; then
  TIMEOUT="${RPOW2_TIMEOUT:-6}"
  RETRY_SLEEP="${RPOW2_RETRY_SLEEP:-2}"
  CHALLENGE_FAILURE_SLEEP="${RPOW2_CHALLENGE_FAILURE_SLEEP:-2}"
  PREFETCH="${RPOW2_PREFETCH:-1024}"
  FETCHERS="${RPOW2_FETCHERS:-128}"
  MINTERS="${RPOW2_MINTERS:-24}"
  CHALLENGE_BACKOFF_MIN="${RPOW2_CHALLENGE_BACKOFF_MIN:-0.25}"
  CHALLENGE_BACKOFF_MAX="${RPOW2_CHALLENGE_BACKOFF_MAX:-3}"
  ERROR_LOG_INTERVAL="${RPOW2_ERROR_LOG_INTERVAL:-3}"
  ADAPT_LOW_RATIO="${RPOW2_ADAPT_LOW_RATIO:-0.4}"
  ADAPT_HIGH_RATIO="${RPOW2_ADAPT_HIGH_RATIO:-0.9}"
  ADAPT_MINT_TRIGGER="${RPOW2_ADAPT_MINT_TRIGGER:-8}"
  ADAPT_MINT_MODE_FETCHERS="${RPOW2_ADAPT_MINT_MODE_FETCHERS:-4}"
elif [ "$PROFILE" = "fast" ]; then
  TIMEOUT="${RPOW2_TIMEOUT:-12}"
  RETRY_SLEEP="${RPOW2_RETRY_SLEEP:-2}"
  CHALLENGE_FAILURE_SLEEP="${RPOW2_CHALLENGE_FAILURE_SLEEP:-2}"
  PREFETCH="${RPOW2_PREFETCH:-256}"
  FETCHERS="${RPOW2_FETCHERS:-32}"
  MINTERS="${RPOW2_MINTERS:-8}"
  CHALLENGE_BACKOFF_MIN="${RPOW2_CHALLENGE_BACKOFF_MIN:-0.5}"
  CHALLENGE_BACKOFF_MAX="${RPOW2_CHALLENGE_BACKOFF_MAX:-12}"
  ERROR_LOG_INTERVAL="${RPOW2_ERROR_LOG_INTERVAL:-5}"
  ADAPT_LOW_RATIO="${RPOW2_ADAPT_LOW_RATIO:-0.25}"
  ADAPT_HIGH_RATIO="${RPOW2_ADAPT_HIGH_RATIO:-0.75}"
  ADAPT_MINT_TRIGGER="${RPOW2_ADAPT_MINT_TRIGGER:-12}"
  ADAPT_MINT_MODE_FETCHERS="${RPOW2_ADAPT_MINT_MODE_FETCHERS:-2}"
else
  TIMEOUT="${RPOW2_TIMEOUT:-45}"
  RETRY_SLEEP="${RPOW2_RETRY_SLEEP:-2}"
  CHALLENGE_FAILURE_SLEEP="${RPOW2_CHALLENGE_FAILURE_SLEEP:-2}"
  PREFETCH="${RPOW2_PREFETCH:-96}"
  FETCHERS="${RPOW2_FETCHERS:-8}"
  MINTERS="${RPOW2_MINTERS:-8}"
  CHALLENGE_BACKOFF_MIN="${RPOW2_CHALLENGE_BACKOFF_MIN:-1}"
  CHALLENGE_BACKOFF_MAX="${RPOW2_CHALLENGE_BACKOFF_MAX:-60}"
  ERROR_LOG_INTERVAL="${RPOW2_ERROR_LOG_INTERVAL:-20}"
  ADAPT_LOW_RATIO="${RPOW2_ADAPT_LOW_RATIO:-0.2}"
  ADAPT_HIGH_RATIO="${RPOW2_ADAPT_HIGH_RATIO:-0.65}"
  ADAPT_MINT_TRIGGER="${RPOW2_ADAPT_MINT_TRIGGER:-16}"
  ADAPT_MINT_MODE_FETCHERS="${RPOW2_ADAPT_MINT_MODE_FETCHERS:-1}"
fi
ADAPT_LOG_INTERVAL="${RPOW2_ADAPT_LOG_INTERVAL:-5}"
MINT_BACKOFF_MIN="${RPOW2_MINT_BACKOFF_MIN:-2}"
MINT_BACKOFF_MAX="${RPOW2_MINT_BACKOFF_MAX:-60}"
MINT_DEFER_RATIO="${RPOW2_MINT_DEFER_RATIO:-0.5}"
MINT_MAX_DEFER="${RPOW2_MINT_MAX_DEFER:-15}"
MINT_PRIORITY_BACKLOG="${RPOW2_MINT_PRIORITY_BACKLOG:-32}"
MINT_LEASE_SECONDS="${RPOW2_MINT_LEASE_SECONDS:-300}"
RUN_ARGS=(
  --device 0
  --batch-iters 1024
  --progress-interval 10
  --retry-sleep "$RETRY_SLEEP"
  --timeout "$TIMEOUT"
  --prefetch "$PREFETCH"
  --challenge-workers "$FETCHERS"
  --mint-workers "$MINTERS"
  --mint-backlog 4096
  --challenge-backoff-min "$CHALLENGE_BACKOFF_MIN"
  --challenge-backoff-max "$CHALLENGE_BACKOFF_MAX"
  --challenge-failure-sleep "$CHALLENGE_FAILURE_SLEEP"
  --no-challenge-global-backoff
  --mint-backoff-min "$MINT_BACKOFF_MIN"
  --mint-backoff-max "$MINT_BACKOFF_MAX"
  --mint-defer-until-challenges-ratio "$MINT_DEFER_RATIO"
  --mint-max-defer "$MINT_MAX_DEFER"
  --mint-priority-backlog "$MINT_PRIORITY_BACKLOG"
  --mint-lease-seconds "$MINT_LEASE_SECONDS"
  --adapt-low-watermark-ratio "$ADAPT_LOW_RATIO"
  --adapt-high-watermark-ratio "$ADAPT_HIGH_RATIO"
  --adapt-mint-backlog-trigger "$ADAPT_MINT_TRIGGER"
  --adapt-mint-mode-fetchers "$ADAPT_MINT_MODE_FETCHERS"
  --adapt-log-interval "$ADAPT_LOG_INTERVAL"
  --error-log-interval "$ERROR_LOG_INTERVAL"
)

pid_running() {
  local pid="$1"
  [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
}

fleet_pids() {
  [ -f "$PID_FILE" ] || return 0
  awk '{print $1}' "$PID_FILE"
}

running_count() {
  local count=0
  local pid
  while read -r pid; do
    if pid_running "$pid"; then
      count=$((count + 1))
    fi
  done < <(fleet_pids)
  echo "$count"
}

stop_pid() {
  local pid="$1"
  if ! pid_running "$pid"; then
    return 1
  fi

  kill -TERM "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 40); do
    if ! pid_running "$pid"; then
      return 0
    fi
    sleep 0.25
  done
  kill -KILL "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  return 0
}

stop_fleet_pids() {
  local stopped=0
  local skipped=0
  local pid
  while read -r pid; do
    [ -n "$pid" ] || continue
    if stop_pid "$pid"; then
      stopped=$((stopped + 1))
    else
      skipped=$((skipped + 1))
    fi
  done < <(fleet_pids)
  rm -f "$PID_FILE"
  echo "fleet stop summary stopped=${stopped} skipped=${skipped}"
}

stop_legacy_lane_pids() {
  local stopped=0
  local skipped=0
  local pid_file
  for pid_file in "${LEGACY_BASE}"_lane*.pid; do
    [ -e "$pid_file" ] || continue
    pid="$(cat "$pid_file" 2>/dev/null || true)"
    if stop_pid "$pid"; then
      stopped=$((stopped + 1))
    else
      skipped=$((skipped + 1))
    fi
    rm -f "$pid_file"
  done
  echo "legacy stop summary stopped=${stopped} skipped=${skipped}"
}

case "$ACTION" in
  start)
    current="$(running_count)"
    if [ "$current" -gt 0 ]; then
      echo "already running lanes=${current}; use restart ${LANES} to replace"
      exit 0
    fi

    : > "$PID_FILE"
    echo "starting ${LANES} GPU mining lanes log=${FLEET_LOG} pid_file=${PID_FILE}"
    echo "internal_pipeline profile=${PROFILE} timeout=${TIMEOUT}s retry_sleep=${RETRY_SLEEP}s challenge_failure_sleep=${CHALLENGE_FAILURE_SLEEP}s prefetch=${PREFETCH} challenge_workers=${FETCHERS} mint_workers=${MINTERS} challenge_global_backoff=off adapt_low=${ADAPT_LOW_RATIO} adapt_high=${ADAPT_HIGH_RATIO} mint_trigger=${ADAPT_MINT_TRIGGER}"
    for i in $(seq 1 "$LANES"); do
      setsid env RPOW2_LANE="$i" python3 -u "$MINER" run "${RUN_ARGS[@]}" >> "$FLEET_LOG" 2>&1 &
      pid="$!"
      printf '%s %s\n' "$pid" "$i" >> "$PID_FILE"
      if [ $((i % 50)) -eq 0 ]; then
        echo "start progress ${i}/${LANES}"
      fi
    done
    echo "start summary started=${LANES} log=${FLEET_LOG} pid_file=${PID_FILE}"
    ;;
  stop)
    echo "stopping fleet pid_file=${PID_FILE}"
    stop_fleet_pids
    ;;
  stop-all)
    echo "stopping fleet and legacy lane pid files"
    stop_fleet_pids
    stop_legacy_lane_pids
    ;;
  restart)
    "$0" stop-all
    RPOW2_PROFILE="$PROFILE" "$0" start "$LANES"
    ;;
  status)
    echo "running_lanes=$(running_count)"
    echo "pid_file=${PID_FILE}"
    echo "log=${FLEET_LOG}"
    if [ -f "$FLEET_LOG" ]; then
      echo "--- recent log ---"
      tail -n 40 "$FLEET_LOG"
    fi
    ;;
  count)
    running_count
    ;;
  balance)
    python3 "$MINER" preflight | grep '^me='
    ;;
  tail)
    tail -f "$FLEET_LOG"
    ;;
  clean)
    echo "cleaning old generated rpow2 logs and legacy lane pid files"
    rm -f "${LEGACY_BASE}"_lane*.pid
    rm -f /root/rpow2_gpu_lane*.log
    rm -f /root/rpow2_parallel_test.log /root/rpow2_gpu_miner.log /root/rpow2_fast_miner.log
    touch "$FLEET_LOG"
    ls -lh "$FLEET_LOG" "$PID_FILE" 2>/dev/null || true
    ;;
  *)
    echo "usage: $0 {start|aggressive|turbo|balanced|stop|stop-all|restart|restart-aggressive|restart-turbo|restart-balanced|status|count|balance|tail|clean} [lanes]" >&2
    echo "examples:" >&2
    echo "  $0 restart 2" >&2
    echo "  $0 restart-turbo 2" >&2
    echo "  $0 restart-balanced 2" >&2
    echo "  $0 status" >&2
    echo "  $0 tail" >&2
    exit 2
    ;;
esac
