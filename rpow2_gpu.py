#!/usr/bin/env python3
"""
GPU protocol-level RPOW2 miner.

Python handles the API protocol:
  POST /challenge -> run CUDA nonce search -> POST /mint

The CUDA helper must be compiled first:
  nvcc -O3 -std=c++17 -o /root/rpow2_cuda_search /root/rpow2_cuda_search.cu
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path
import queue
import random
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen


DEFAULT_API_URL = "https://api.rpow2.com"
DEFAULT_COOKIE_FILE = Path("/root/.rpow2_cookie")
DEFAULT_CUDA_HELPER = Path("/root/rpow2_cuda_search")
DEFAULT_PID_FILE = Path("/root/rpow2_gpu_miner.pid")
DEFAULT_LOG_FILE = Path("/root/rpow2_gpu_miner.log")
DEFAULT_MINT_STORE = Path("/root/rpow2_mints.sqlite3")

COOKIE_ATTR_NAMES = {
    "domain",
    "expires",
    "httponly",
    "max-age",
    "path",
    "samesite",
    "secure",
}

RUNNING = True
ACTIVE_GPU_PROCESS: subprocess.Popen[str] | None = None


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def redact(value: Any) -> str:
    text = str(value)
    text = re.sub(r"rpow_session=([^;\s]+)", "rpow_session=<redacted>", text, flags=re.I)
    text = re.sub(r"(cookie\s*[:=]\s*)([^\n]+)", r"\1<redacted>", text, flags=re.I)
    return text


class LiveLogger:
    def __init__(self) -> None:
        lane = os.environ.get("RPOW2_LANE", "").strip()
        self.prefix = f"[lane {lane}] " if lane else ""
        self.lock = threading.Lock()

    def log(self, message: str) -> None:
        with self.lock:
            print(f"[{now()}] {self.prefix}{redact(message)}", flush=True)


def request_stop(signum: int, _frame: Any) -> None:
    global RUNNING
    RUNNING = False
    print(f"[{now()}] received signal {signum}, shutting down", flush=True)
    if ACTIVE_GPU_PROCESS and ACTIVE_GPU_PROCESS.poll() is None:
        ACTIVE_GPU_PROCESS.terminate()


def install_signal_handlers() -> None:
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)


def sleep_while_running(seconds: float) -> None:
    deadline = time.monotonic() + max(0.0, seconds)
    while RUNNING and time.monotonic() < deadline:
        time.sleep(min(0.25, deadline - time.monotonic()))


def parse_cookie_header(cookie_file: Path) -> str:
    raw = cookie_file.read_text(encoding="utf-8").strip()
    if not raw:
        raise RuntimeError(f"cookie file is empty: {cookie_file}")

    if raw.lower().startswith("cookie:"):
        raw = raw.split(":", 1)[1].strip()

    pairs: list[str] = []
    for item in raw.replace("\n", ";").split(";"):
        item = item.strip()
        if not item or "=" not in item:
            continue
        name, value = item.split("=", 1)
        name = name.strip()
        value = value.strip()
        if not name or name.lower() in COOKIE_ATTR_NAMES:
            continue
        pairs.append(f"{name}={value}")

    if not pairs:
        raise RuntimeError(f"no usable cookie pairs found in {cookie_file}")
    return "; ".join(pairs)


class Rpow2Api:
    def __init__(self, api_url: str, cookie_header: str, timeout: float) -> None:
        self.api_url = api_url.rstrip("/") + "/"
        self.cookie_header = cookie_header
        self.timeout = timeout

    def request(self, method: str, path: str, payload: Any | None = None) -> Any:
        data = None
        headers = {
            "accept": "application/json",
            "cookie": self.cookie_header,
            "origin": "https://rpow2.com",
            "referer": "https://rpow2.com/",
            "user-agent": "rpow2-gpu-miner/1.0",
        }
        if payload is not None:
            data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            headers["content-type"] = "application/json"

        request = Request(urljoin(self.api_url, path.lstrip("/")), data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = response.read()
                if response.status == 204 or not body:
                    return None
                return json.loads(body.decode("utf-8"))
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                detail = json.loads(body)
            except json.JSONDecodeError:
                detail = body
            raise RuntimeError(f"HTTP {exc.code} {method} {path}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"request failed {method} {path}: {exc}") from exc

    def me(self) -> Any:
        return self.request("GET", "/me")

    def ledger(self) -> Any:
        return self.request("GET", "/ledger")

    def challenge(self) -> Any:
        return self.request("POST", "/challenge")

    def mint(self, challenge_id: str, solution_nonce: str) -> Any:
        return self.request(
            "POST",
            "/mint",
            {
                "challenge_id": challenge_id,
                "solution_nonce": str(solution_nonce),
            },
        )


def classify_api_error(exc: Exception) -> str:
    text = str(exc).replace("\n", " ")
    markers = [
        "HTTP 429",
        "HTTP 500",
        "HTTP 502",
        "HTTP 503",
        "HTTP 504",
        "UNEXPECTED_EOF_WHILE_READING",
        "Connection reset by peer",
        "Remote end closed connection",
        "timed out",
    ]
    for marker in markers:
        if marker in text:
            return marker
    if "HTTP 401" in text:
        return "HTTP 401"
    if "HTTP 403" in text:
        return "HTTP 403"
    return text[:120]


def is_auth_error(exc: Exception) -> bool:
    text = str(exc)
    return "HTTP 401" in text or "HTTP 403" in text


def is_retryable_api_error(exc: Exception) -> bool:
    text = str(exc)
    retryable_markers = (
        "HTTP 408",
        "HTTP 429",
        "HTTP 500",
        "HTTP 502",
        "HTTP 503",
        "HTTP 504",
        "UNEXPECTED_EOF_WHILE_READING",
        "Connection reset by peer",
        "Remote end closed connection",
        "timed out",
        "request failed",
        "urlopen error",
    )
    return any(marker in text for marker in retryable_markers)


class ApiThrottle:
    def __init__(
        self,
        label: str,
        logger: LiveLogger,
        base_sleep: float,
        max_sleep: float,
        min_gap: float,
        jitter: float,
        log_interval: float,
        global_backoff: bool = True,
    ) -> None:
        self.label = label
        self.logger = logger
        self.base_sleep = max(0.1, base_sleep)
        self.max_sleep = max(self.base_sleep, max_sleep)
        self.min_gap = max(0.0, min_gap)
        self.jitter = max(0.0, jitter)
        self.log_interval = max(1.0, log_interval)
        self.global_backoff = global_backoff
        self.lock = threading.Lock()
        self.next_allowed = 0.0
        self.backoff = 0.0
        self.successes = 0
        self.counts: Counter[str] = Counter()
        self.last_emit = time.monotonic()

    def wait(self, stop_event: threading.Event) -> bool:
        while RUNNING and not stop_event.is_set():
            with self.lock:
                delay = self.next_allowed - time.monotonic()
            if delay <= 0:
                return True
            sleep_while_running(min(delay, 0.5))
        return False

    def record_success(self) -> None:
        with self.lock:
            if self.backoff > 0:
                self.successes += 1
                if self.successes >= 3:
                    self.backoff *= 0.5
                    self.successes = 0
                    if self.backoff < self.base_sleep * 0.5:
                        self.backoff = 0.0
            if self.min_gap > 0:
                self.next_allowed = max(self.next_allowed, time.monotonic() + self.min_gap)

    def record_failure(self, exc: Exception) -> bool:
        retryable = is_retryable_api_error(exc)
        kind = classify_api_error(exc)
        now_monotonic = time.monotonic()

        with self.lock:
            self.counts[kind] += 1
            if retryable and self.global_backoff:
                self.backoff = min(
                    self.max_sleep,
                    max(self.base_sleep, self.backoff * 1.7 if self.backoff else self.base_sleep),
                )
                delay = self.backoff * (1.0 + random.uniform(0.0, self.jitter))
                self.next_allowed = max(self.next_allowed, now_monotonic + delay)
                self.successes = 0
            elif retryable:
                delay = 0.0
                self.successes = 0
            else:
                delay = 0.0

            should_emit = now_monotonic - self.last_emit >= self.log_interval
            if should_emit:
                snapshot = dict(self.counts)
                self.counts.clear()
                self.last_emit = now_monotonic
                current_backoff = self.backoff
            else:
                snapshot = {}
                current_backoff = self.backoff

        if should_emit:
            details = ", ".join(f"{key}={value}" for key, value in sorted(snapshot.items()))
            self.logger.log(
                f"{self.label} errors: {details}; retryable={retryable} "
                f"backoff={current_backoff:.1f}s next_delay={delay:.1f}s"
            )
        return retryable


class MintStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(str(self.path), timeout=30.0, check_same_thread=False)
        with self.lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pending_mints (
                    challenge_id TEXT PRIMARY KEY,
                    nonce TEXT NOT NULL,
                    solved INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'pending',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    owner TEXT,
                    lease_until REAL NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            columns = {
                row[1]
                for row in self.conn.execute("PRAGMA table_info(pending_mints)").fetchall()
            }
            if "owner" not in columns:
                self.conn.execute("ALTER TABLE pending_mints ADD COLUMN owner TEXT")
            if "lease_until" not in columns:
                self.conn.execute("ALTER TABLE pending_mints ADD COLUMN lease_until REAL NOT NULL DEFAULT 0")
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_pending_mints_status_updated "
                "ON pending_mints(status, updated_at)"
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_pending_mints_status_lease "
                "ON pending_mints(status, lease_until)"
            )
            self.conn.commit()

    def add_pending(self, challenge_id: str, nonce: str, solved: int, owner: str, lease_seconds: float) -> bool:
        timestamp = time.time()
        lease_until = timestamp + max(30.0, lease_seconds)
        with self.lock:
            self.conn.execute(
                """
                INSERT OR IGNORE INTO pending_mints
                    (challenge_id, nonce, solved, status, owner, lease_until, created_at, updated_at)
                VALUES (?, ?, ?, 'inflight', ?, ?, ?, ?)
                """,
                (challenge_id, nonce, solved, owner, lease_until, timestamp, timestamp),
            )
            row = self.conn.execute(
                "SELECT status FROM pending_mints WHERE challenge_id = ?",
                (challenge_id,),
            ).fetchone()
            self.conn.commit()
        return bool(row and row[0] in {"pending", "inflight"})

    def claim_pending(self, limit: int, owner: str, lease_seconds: float) -> list[dict[str, Any]]:
        timestamp = time.time()
        lease_until = timestamp + max(30.0, lease_seconds)
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            rows = self.conn.execute(
                """
                SELECT challenge_id, nonce, solved
                FROM pending_mints
                WHERE status = 'pending'
                   OR (status = 'inflight' AND lease_until < ?)
                ORDER BY updated_at ASC
                LIMIT ?
                """,
                (timestamp, max(1, limit)),
            ).fetchall()
            self.conn.executemany(
                """
                UPDATE pending_mints
                SET status = 'inflight', owner = ?, lease_until = ?, updated_at = ?
                WHERE challenge_id = ?
                """,
                [(owner, lease_until, timestamp, row[0]) for row in rows],
            )
            self.conn.commit()
        return [
            {"challenge_id": str(row[0]), "nonce": str(row[1]), "solved": int(row[2]), "queued_at": 0.0}
            for row in rows
        ]

    def pending(self, limit: int) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                """
                SELECT challenge_id, nonce, solved
                FROM pending_mints
                WHERE status = 'pending'
                ORDER BY updated_at ASC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        return [
            {"challenge_id": str(row[0]), "nonce": str(row[1]), "solved": int(row[2]), "queued_at": 0.0}
            for row in rows
        ]

    def mark_attempt(self, challenge_id: str, exc: Exception, owner: str, lease_seconds: float) -> None:
        timestamp = time.time()
        lease_until = timestamp + max(30.0, lease_seconds)
        error = redact(classify_api_error(exc))
        with self.lock:
            self.conn.execute(
                """
                UPDATE pending_mints
                SET attempts = attempts + 1,
                    last_error = ?,
                    status = 'inflight',
                    owner = ?,
                    lease_until = ?,
                    updated_at = ?
                WHERE (challenge_id = ? AND status = 'pending')
                   OR (challenge_id = ? AND status = 'inflight')
                """,
                (error, owner, lease_until, timestamp, challenge_id, challenge_id),
            )
            self.conn.commit()

    def mark_done(self, challenge_id: str) -> None:
        timestamp = time.time()
        with self.lock:
            self.conn.execute(
                """
                UPDATE pending_mints
                SET status = 'done', updated_at = ?, last_error = NULL
                WHERE challenge_id = ?
                """,
                (timestamp, challenge_id),
            )
            self.conn.commit()

    def mark_failed(self, challenge_id: str, exc: Exception) -> None:
        timestamp = time.time()
        error = redact(classify_api_error(exc))
        with self.lock:
            self.conn.execute(
                """
                UPDATE pending_mints
                SET status = 'failed', last_error = ?, updated_at = ?
                WHERE challenge_id = ?
                """,
                (error, timestamp, challenge_id),
            )
            self.conn.commit()

    def close(self) -> None:
        with self.lock:
            self.conn.close()


def run_cuda_search(args: argparse.Namespace, nonce_prefix: str, difficulty_bits: int, logger: LiveLogger) -> dict[str, Any] | None:
    global ACTIVE_GPU_PROCESS

    helper = Path(args.cuda_helper)
    if not helper.exists():
        raise RuntimeError(f"CUDA helper missing: {helper}")

    command = [
        str(helper),
        nonce_prefix,
        str(difficulty_bits),
        "--device",
        str(args.device),
        "--threads",
        str(args.cuda_threads),
        "--batch-iters",
        str(args.batch_iters),
        "--progress-ms",
        str(int(args.progress_interval * 1000)),
    ]
    if args.blocks:
        command.extend(["--blocks", str(args.blocks)])

    logger.log("gpu search starting " + " ".join(command))
    ACTIVE_GPU_PROCESS = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    result: dict[str, Any] | None = None
    try:
        assert ACTIVE_GPU_PROCESS.stdout is not None
        for raw_line in ACTIVE_GPU_PROCESS.stdout:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("RESULT "):
                result = json.loads(line[len("RESULT ") :])
                logger.log(
                    f"gpu found nonce={result['nonce']} hash={result['hash']} "
                    f"hashes~={result['hashes']} elapsed={float(result['elapsed']):.2f}s "
                    f"rate={float(result['rate_mh']):.2f} MH/s"
                )
                continue
            logger.log("gpu " + line)

        return_code = ACTIVE_GPU_PROCESS.wait()
        if return_code != 0 and RUNNING:
            raise RuntimeError(f"CUDA helper exited with code {return_code}")
        return result
    finally:
        if ACTIVE_GPU_PROCESS and ACTIVE_GPU_PROCESS.poll() is None:
            ACTIVE_GPU_PROCESS.terminate()
            try:
                ACTIVE_GPU_PROCESS.wait(timeout=2)
            except subprocess.TimeoutExpired:
                ACTIVE_GPU_PROCESS.kill()
        ACTIVE_GPU_PROCESS = None


class PipelineState:
    def __init__(self) -> None:
        self.minted = 0
        self.solved = 0
        self.lock = threading.Lock()

    def add_solved(self) -> int:
        with self.lock:
            self.solved += 1
            return self.solved

    def add_minted(self) -> int:
        with self.lock:
            self.minted += 1
            return self.minted

    def should_stop(self, args: argparse.Namespace) -> bool:
        with self.lock:
            return bool(args.once and self.minted >= 1) or bool(args.max_mints and self.minted >= args.max_mints)


class AdaptiveScheduler:
    def __init__(self, args: argparse.Namespace, logger: LiveLogger) -> None:
        self.args = args
        self.logger = logger
        self.low_watermark = max(0, int(args.prefetch * args.adapt_low_watermark_ratio))
        self.high_watermark = max(self.low_watermark + 1, int(args.prefetch * args.adapt_high_watermark_ratio))
        self.mint_backlog_trigger = max(1, int(args.adapt_mint_backlog_trigger))
        self.mint_mode_fetchers = max(0, int(args.adapt_mint_mode_fetchers))
        self.log_interval = max(1.0, float(args.adapt_log_interval))
        self.lock = threading.Lock()
        self.mode = ""
        self.last_log = 0.0
        self.challenge_ok = 0
        self.challenge_fail = 0
        self.mint_ok = 0
        self.mint_fail = 0

    def record_challenge_success(self) -> None:
        with self.lock:
            self.challenge_ok += 1

    def record_challenge_failure(self) -> None:
        with self.lock:
            self.challenge_fail += 1

    def record_mint_success(self) -> None:
        with self.lock:
            self.mint_ok += 1

    def record_mint_failure(self) -> None:
        with self.lock:
            self.mint_fail += 1

    def choose_mode(self, challenge_size: int, mint_size: int) -> str:
        if challenge_size <= self.low_watermark:
            return "challenge"
        if mint_size >= self.mint_backlog_trigger and challenge_size >= self.low_watermark:
            return "mint"
        if mint_size > 0 and challenge_size >= self.high_watermark:
            return "mint"
        return "balanced"

    def snapshot(self, challenge_queue: queue.Queue[dict[str, Any]], mint_queue: queue.Queue[dict[str, Any]]) -> tuple[str, int, int]:
        challenge_size = challenge_queue.qsize()
        mint_size = mint_queue.qsize()
        mode = self.choose_mode(challenge_size, mint_size)
        should_log = False
        with self.lock:
            if mode != self.mode:
                self.mode = mode
                should_log = True
            elif time.monotonic() - self.last_log >= self.log_interval:
                should_log = True
            if should_log:
                self.last_log = time.monotonic()
                challenge_ok = self.challenge_ok
                challenge_fail = self.challenge_fail
                mint_ok = self.mint_ok
                mint_fail = self.mint_fail
        if should_log:
            self.logger.log(
                f"adaptive mode={mode} challenge_queue={challenge_size}/{self.args.prefetch} "
                f"mint_backlog={mint_size}/{self.args.mint_backlog} "
                f"watermark={self.low_watermark}-{self.high_watermark} "
                f"api_counts challenge_ok={challenge_ok} challenge_fail={challenge_fail} "
                f"mint_ok={mint_ok} mint_fail={mint_fail}"
            )
        return mode, challenge_size, mint_size

    def should_fetch_challenge(
        self,
        worker_id: int,
        challenge_queue: queue.Queue[dict[str, Any]],
        mint_queue: queue.Queue[dict[str, Any]],
    ) -> bool:
        mode, challenge_size, _mint_size = self.snapshot(challenge_queue, mint_queue)
        if challenge_queue.full():
            return False
        if mode == "challenge":
            return True
        if mode == "mint":
            return worker_id <= self.mint_mode_fetchers and challenge_size < self.high_watermark
        return challenge_size < self.high_watermark

    def should_submit_mint_now(
        self,
        challenge_queue: queue.Queue[dict[str, Any]],
        mint_queue: queue.Queue[dict[str, Any]],
        queued_at: float,
    ) -> bool:
        mode, challenge_size, mint_size = self.snapshot(challenge_queue, mint_queue)
        if mode == "mint":
            return True
        if mint_size + 1 >= self.mint_backlog_trigger:
            return True
        if challenge_size >= int(max(0, self.args.prefetch) * max(0.0, self.args.mint_defer_until_challenges_ratio)):
            return True
        max_defer = max(0.0, self.args.mint_max_defer)
        return bool(max_defer and time.time() - queued_at >= max_defer)


def challenge_fetcher(
    worker_id: int,
    api: Rpow2Api,
    args: argparse.Namespace,
    challenge_queue: queue.Queue[dict[str, Any]],
    mint_queue: queue.Queue[dict[str, Any]],
    stop_event: threading.Event,
    throttle: ApiThrottle,
    scheduler: AdaptiveScheduler,
    logger: LiveLogger,
) -> None:
    while RUNNING and not stop_event.is_set():
        if not throttle.wait(stop_event):
            break
        try:
            if not scheduler.should_fetch_challenge(worker_id, challenge_queue, mint_queue):
                time.sleep(0.05)
                continue
            challenge = api.challenge()
            throttle.record_success()
            scheduler.record_challenge_success()
            challenge_queue.put(challenge, timeout=1)
            if args.fetch_log_interval and worker_id == 1:
                logger.log(f"prefetch queue={challenge_queue.qsize()}/{args.prefetch}")
        except queue.Full:
            continue
        except Exception as exc:
            if is_auth_error(exc):
                logger.log(f"challenge worker {worker_id} fatal auth error: {exc}")
                stop_event.set()
                break
            scheduler.record_challenge_failure()
            retryable = throttle.record_failure(exc)
            if not retryable:
                logger.log(f"challenge worker {worker_id} non-retryable error: {exc}")
                stop_event.set()
                break
            if args.challenge_failure_sleep > 0:
                sleep_while_running(args.challenge_failure_sleep)


def wait_for_mint_turn(
    args: argparse.Namespace,
    challenge_queue: queue.Queue[dict[str, Any]],
    mint_queue: queue.Queue[dict[str, Any]],
    item: dict[str, Any],
    stop_event: threading.Event,
    scheduler: AdaptiveScheduler,
) -> bool:
    queued_at = float(item.get("queued_at", time.time()))

    while RUNNING and not stop_event.is_set():
        if scheduler.should_submit_mint_now(challenge_queue, mint_queue, queued_at):
            return True
        time.sleep(0.1)
    return False


def mint_worker(
    worker_id: int,
    api: Rpow2Api,
    args: argparse.Namespace,
    challenge_queue: queue.Queue[dict[str, Any]],
    mint_queue: queue.Queue[dict[str, Any]],
    stop_event: threading.Event,
    state: PipelineState,
    store: MintStore,
    throttle: ApiThrottle,
    owner: str,
    scheduler: AdaptiveScheduler,
    logger: LiveLogger,
) -> None:
    while RUNNING and not stop_event.is_set():
        try:
            item = mint_queue.get(timeout=1)
        except queue.Empty:
            continue

        try:
            if not wait_for_mint_turn(args, challenge_queue, mint_queue, item, stop_event, scheduler):
                continue
            while RUNNING and not stop_event.is_set():
                if not throttle.wait(stop_event):
                    break
                try:
                    minted_token = api.mint(str(item["challenge_id"]), str(item["nonce"]))
                    throttle.record_success()
                    scheduler.record_mint_success()
                    store.mark_done(str(item["challenge_id"]))
                    minted = state.add_minted()
                    logger.log(
                        f"minted count={minted} solved={state.solved} "
                        f"response={json.dumps(minted_token, ensure_ascii=False)}"
                    )
                    if state.should_stop(args):
                        stop_event.set()
                    break
                except Exception as exc:
                    if is_auth_error(exc):
                        logger.log(f"mint worker {worker_id} fatal auth error: {exc}")
                        stop_event.set()
                        break
                    if not args.mint_retry_forever and not is_retryable_api_error(exc):
                        store.mark_failed(str(item["challenge_id"]), exc)
                        logger.log(
                            f"mint worker {worker_id} dropped non-retryable mint "
                            f"challenge_id={item['challenge_id']}: {exc}"
                        )
                        break
                    store.mark_attempt(str(item["challenge_id"]), exc, owner, args.mint_lease_seconds)
                    scheduler.record_mint_failure()
                    throttle.record_failure(exc)
                    sleep_while_running(args.retry_sleep)
        finally:
            mint_queue.task_done()


def command_run(args: argparse.Namespace) -> int:
    install_signal_handlers()
    logger = LiveLogger()
    cookie = parse_cookie_header(args.cookie_file)
    api = Rpow2Api(args.api_url, cookie, args.timeout)
    state = PipelineState()
    store = MintStore(args.mint_store)
    lane = os.environ.get("RPOW2_LANE", "0").strip() or "0"
    mint_owner = f"pid={os.getpid()}:lane={lane}"
    challenge_throttle = ApiThrottle(
        label="challenge",
        logger=logger,
        base_sleep=args.challenge_backoff_min,
        max_sleep=args.challenge_backoff_max,
        min_gap=args.challenge_min_gap,
        jitter=args.challenge_backoff_jitter,
        log_interval=args.error_log_interval,
        global_backoff=args.challenge_global_backoff,
    )
    mint_throttle = ApiThrottle(
        label="mint",
        logger=logger,
        base_sleep=args.mint_backoff_min,
        max_sleep=args.mint_backoff_max,
        min_gap=args.mint_min_gap,
        jitter=args.challenge_backoff_jitter,
        log_interval=args.error_log_interval,
        global_backoff=False,
    )
    stop_event = threading.Event()
    challenge_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=max(1, int(args.prefetch)))
    mint_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=max(1, int(args.mint_backlog)))
    scheduler = AdaptiveScheduler(args, logger)

    logger.log(
        f"gpu protocol miner starting api={args.api_url} device={args.device} "
        f"cookie_pairs={len(cookie.split('; '))} "
        f"prefetch={args.prefetch} challenge_workers={args.challenge_workers} "
        f"mint_workers={args.mint_workers} adaptive_low={scheduler.low_watermark} "
        f"adaptive_high={scheduler.high_watermark} mint_trigger={scheduler.mint_backlog_trigger} "
        f"mint_store={args.mint_store}"
    )

    fetch_threads = [
        threading.Thread(
            target=challenge_fetcher,
            args=(
                worker_id,
                api,
                args,
                challenge_queue,
                mint_queue,
                stop_event,
                challenge_throttle,
                scheduler,
                logger,
            ),
            daemon=True,
        )
        for worker_id in range(1, max(1, int(args.challenge_workers)) + 1)
    ]
    mint_threads = [
        threading.Thread(
            target=mint_worker,
            args=(
                worker_id,
                api,
                args,
                challenge_queue,
                mint_queue,
                stop_event,
                state,
                store,
                mint_throttle,
                mint_owner,
                scheduler,
                logger,
            ),
            daemon=True,
        )
        for worker_id in range(1, max(1, int(args.mint_workers)) + 1)
    ]

    for thread in fetch_threads + mint_threads:
        thread.start()

    try:
        restored = 0
        for pending_item in store.claim_pending(args.resume_mints, mint_owner, args.mint_lease_seconds):
            while RUNNING and not stop_event.is_set():
                try:
                    mint_queue.put(pending_item, timeout=1)
                    restored += 1
                    break
                except queue.Full:
                    continue
        if restored:
            logger.log(f"restored pending mint jobs={restored} from {args.mint_store}")

        while RUNNING and not stop_event.is_set():
            try:
                challenge = challenge_queue.get(timeout=1)
            except queue.Empty:
                continue

            challenge_id = challenge["challenge_id"]
            nonce_prefix = challenge["nonce_prefix"]
            difficulty_bits = int(challenge["difficulty_bits"])
            logger.log(
                f"challenge id={challenge_id} prefix={nonce_prefix} "
                f"difficulty_bits={difficulty_bits} device={args.device} "
                f"queue={challenge_queue.qsize()}/{args.prefetch}"
            )

            result = run_cuda_search(args, nonce_prefix, difficulty_bits, logger)
            challenge_queue.task_done()
            if not RUNNING or result is None:
                break

            solved = state.add_solved()
            store.add_pending(challenge_id, str(result["nonce"]), solved, mint_owner, args.mint_lease_seconds)
            mint_queue.put(
                {
                    "challenge_id": challenge_id,
                    "nonce": str(result["nonce"]),
                    "solved": solved,
                    "queued_at": time.time(),
                }
            )
            logger.log(
                f"solution queued solved={solved} mint_backlog={mint_queue.qsize()}/{args.mint_backlog}"
            )

            if args.once and solved >= 1:
                logger.log("once mode solved one challenge; waiting for mint")
                while RUNNING and not stop_event.is_set() and not state.should_stop(args):
                    time.sleep(0.25)
                break
    finally:
        stop_event.set()
        for thread in fetch_threads + mint_threads:
            thread.join(timeout=2)
        store.close()

    logger.log("gpu protocol miner stopped")
    return 0


def command_preflight(args: argparse.Namespace) -> int:
    cookie = parse_cookie_header(args.cookie_file)
    api = Rpow2Api(args.api_url, cookie, args.timeout)
    helper = Path(args.cuda_helper)
    me = api.me()
    ledger = api.ledger()
    print(f"me={json.dumps(me, ensure_ascii=False)}")
    print(f"ledger={json.dumps(ledger, ensure_ascii=False)}")
    print(f"cuda_helper={helper} exists={helper.exists()}")
    return 0


def command_benchmark(args: argparse.Namespace) -> int:
    logger = LiveLogger()
    result = run_cuda_search(args, "00", int(args.difficulty_bits), logger)
    if result:
        print(json.dumps(result, ensure_ascii=False))
        return 0
    return 1


def read_pid(pid_file: Path) -> int | None:
    try:
        return int(pid_file.read_text().strip())
    except (FileNotFoundError, ValueError):
        return None


def is_process_running(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def kill_process_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except PermissionError:
        os.kill(pid, signal.SIGTERM)

    for _ in range(40):
        if not is_process_running(pid):
            return
        time.sleep(0.25)

    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except PermissionError:
        os.kill(pid, signal.SIGKILL)


def read_last_lines(path: Path, limit: int) -> list[str]:
    if not path.exists():
        return []
    data = path.read_bytes()[-131072:]
    return data.decode("utf-8", errors="replace").splitlines()[-limit:]


def daemon_start(args: argparse.Namespace) -> int:
    pid_file = Path(args.pid_file)
    log_file = Path(args.log_file)
    existing_pid = read_pid(pid_file)
    if is_process_running(existing_pid):
        print(f"already running pid={existing_pid}")
        print(f"log={log_file}")
        return 0

    if pid_file.exists():
        pid_file.unlink()

    command = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "run",
        "--api-url",
        args.api_url,
        "--cookie-file",
        str(args.cookie_file),
        "--cuda-helper",
        str(args.cuda_helper),
        "--timeout",
        str(args.timeout),
        "--device",
        str(args.device),
        "--cuda-threads",
        str(args.cuda_threads),
        "--batch-iters",
        str(args.batch_iters),
        "--progress-interval",
        str(args.progress_interval),
        "--retry-sleep",
        str(args.retry_sleep),
        "--prefetch",
        str(args.prefetch),
        "--challenge-workers",
        str(args.challenge_workers),
        "--mint-workers",
        str(args.mint_workers),
        "--mint-backlog",
        str(args.mint_backlog),
        "--mint-store",
        str(args.mint_store),
        "--resume-mints",
        str(args.resume_mints),
        "--challenge-backoff-min",
        str(args.challenge_backoff_min),
        "--challenge-backoff-max",
        str(args.challenge_backoff_max),
        "--challenge-backoff-jitter",
        str(args.challenge_backoff_jitter),
        "--challenge-min-gap",
        str(args.challenge_min_gap),
        "--challenge-failure-sleep",
        str(args.challenge_failure_sleep),
        "--mint-backoff-min",
        str(args.mint_backoff_min),
        "--mint-backoff-max",
        str(args.mint_backoff_max),
        "--mint-min-gap",
        str(args.mint_min_gap),
        "--mint-defer-until-challenges-ratio",
        str(args.mint_defer_until_challenges_ratio),
        "--mint-max-defer",
        str(args.mint_max_defer),
        "--mint-priority-backlog",
        str(args.mint_priority_backlog),
        "--mint-lease-seconds",
        str(args.mint_lease_seconds),
        "--adapt-low-watermark-ratio",
        str(args.adapt_low_watermark_ratio),
        "--adapt-high-watermark-ratio",
        str(args.adapt_high_watermark_ratio),
        "--adapt-mint-backlog-trigger",
        str(args.adapt_mint_backlog_trigger),
        "--adapt-mint-mode-fetchers",
        str(args.adapt_mint_mode_fetchers),
        "--adapt-log-interval",
        str(args.adapt_log_interval),
        "--error-log-interval",
        str(args.error_log_interval),
        "--fetch-log-interval",
        str(args.fetch_log_interval),
    ]
    if args.blocks:
        command.extend(["--blocks", str(args.blocks)])
    if args.once:
        command.append("--once")
    if args.max_mints:
        command.extend(["--max-mints", str(args.max_mints)])
    if args.challenge_global_backoff:
        command.append("--challenge-global-backoff")
    else:
        command.append("--no-challenge-global-backoff")
    if args.mint_retry_forever:
        command.append("--mint-retry-forever")
    else:
        command.append("--no-mint-retry-forever")

    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("ab", buffering=0) as log_fp:
        log_fp.write(f"\n[{now()}] ===== gpu daemon start device={args.device} =====\n".encode())
        proc = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )

    pid_file.write_text(f"{proc.pid}\n", encoding="utf-8")
    print(f"started pid={proc.pid}")
    print(f"device={args.device}")
    print(f"log={log_file}")
    return 0


def daemon_stop(args: argparse.Namespace) -> int:
    pid_file = Path(args.pid_file)
    pid = read_pid(pid_file)
    if not is_process_running(pid):
        print("not running")
        if pid_file.exists():
            pid_file.unlink()
        return 0

    assert pid is not None
    kill_process_group(pid)
    if pid_file.exists():
        pid_file.unlink()
    print(f"stopped pid={pid}")
    return 0


def daemon_status(args: argparse.Namespace) -> int:
    pid_file = Path(args.pid_file)
    log_file = Path(args.log_file)
    pid = read_pid(pid_file)
    if is_process_running(pid):
        print(f"running pid={pid}")
    else:
        print("not running")
        if pid_file.exists():
            pid_file.unlink()

    print(f"pid_file={pid_file}")
    print(f"log={log_file}")
    lines = read_last_lines(log_file, args.lines)
    if lines:
        print("--- recent log ---")
        for line in lines:
            print(redact(line))
    return 0


def daemon_restart(args: argparse.Namespace) -> int:
    daemon_stop(args)
    return daemon_start(args)


def add_common_options(parser: argparse.ArgumentParser, include_lines: bool = False) -> None:
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    parser.add_argument("--cookie-file", type=Path, default=DEFAULT_COOKIE_FILE)
    parser.add_argument("--cuda-helper", type=Path, default=DEFAULT_CUDA_HELPER)
    parser.add_argument("--pid-file", type=Path, default=DEFAULT_PID_FILE)
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_FILE)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--blocks", type=int, default=0)
    parser.add_argument("--cuda-threads", type=int, default=256)
    parser.add_argument("--batch-iters", type=int, default=256)
    parser.add_argument("--progress-interval", type=float, default=5)
    parser.add_argument("--retry-sleep", type=float, default=5)
    parser.add_argument("--prefetch", type=int, default=16)
    parser.add_argument("--challenge-workers", type=int, default=4)
    parser.add_argument("--mint-workers", type=int, default=4)
    parser.add_argument("--mint-backlog", type=int, default=1024)
    parser.add_argument("--mint-store", type=Path, default=DEFAULT_MINT_STORE)
    parser.add_argument("--resume-mints", type=int, default=4096)
    parser.add_argument("--challenge-backoff-min", type=float, default=2.0)
    parser.add_argument("--challenge-backoff-max", type=float, default=60.0)
    parser.add_argument("--challenge-backoff-jitter", type=float, default=0.35)
    parser.add_argument("--challenge-min-gap", type=float, default=0.0)
    parser.add_argument("--challenge-failure-sleep", type=float, default=0.05)
    parser.add_argument("--challenge-global-backoff", dest="challenge_global_backoff", action="store_true", default=False)
    parser.add_argument("--no-challenge-global-backoff", dest="challenge_global_backoff", action="store_false")
    parser.add_argument("--mint-backoff-min", type=float, default=2.0)
    parser.add_argument("--mint-backoff-max", type=float, default=60.0)
    parser.add_argument("--mint-min-gap", type=float, default=0.0)
    parser.add_argument("--mint-defer-until-challenges-ratio", type=float, default=0.5)
    parser.add_argument("--mint-max-defer", type=float, default=15.0)
    parser.add_argument("--mint-priority-backlog", type=int, default=32)
    parser.add_argument("--mint-lease-seconds", type=float, default=300.0)
    parser.add_argument("--mint-retry-forever", dest="mint_retry_forever", action="store_true", default=True)
    parser.add_argument("--no-mint-retry-forever", dest="mint_retry_forever", action="store_false")
    parser.add_argument("--adapt-low-watermark-ratio", type=float, default=0.2)
    parser.add_argument("--adapt-high-watermark-ratio", type=float, default=0.65)
    parser.add_argument("--adapt-mint-backlog-trigger", type=int, default=16)
    parser.add_argument("--adapt-mint-mode-fetchers", type=int, default=1)
    parser.add_argument("--adapt-log-interval", type=float, default=10.0)
    parser.add_argument("--error-log-interval", type=float, default=15.0)
    parser.add_argument("--fetch-log-interval", type=int, default=0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--max-mints", type=int, default=0)
    if include_lines:
        parser.add_argument("--lines", type=int, default=50)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run RPOW2 mining through direct API protocol and CUDA")
    subparsers = parser.add_subparsers(dest="command")

    start_parser = subparsers.add_parser("start", help="start in background")
    add_common_options(start_parser)

    run_parser = subparsers.add_parser("run", help="run in foreground")
    add_common_options(run_parser)

    stop_parser = subparsers.add_parser("stop", help="stop background miner")
    add_common_options(stop_parser)

    restart_parser = subparsers.add_parser("restart", help="restart background miner")
    add_common_options(restart_parser)

    status_parser = subparsers.add_parser("status", help="show status and recent log")
    add_common_options(status_parser, include_lines=True)

    preflight_parser = subparsers.add_parser("preflight", help="check cookie, API access, and CUDA helper")
    add_common_options(preflight_parser)

    benchmark_parser = subparsers.add_parser("benchmark", help="measure GPU speed with synthetic difficulty")
    add_common_options(benchmark_parser)
    benchmark_parser.add_argument("--difficulty-bits", type=int, default=28)

    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if not raw_argv:
        raw_argv = ["start"]

    parser = build_parser()
    args = parser.parse_args(raw_argv)

    try:
        if args.command == "run":
            return command_run(args)
        if args.command == "start":
            return daemon_start(args)
        if args.command == "stop":
            return daemon_stop(args)
        if args.command == "restart":
            return daemon_restart(args)
        if args.command == "status":
            return daemon_status(args)
        if args.command == "preflight":
            return command_preflight(args)
        if args.command == "benchmark":
            return command_benchmark(args)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(redact(f"error: {exc}"), file=sys.stderr)
        return 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
