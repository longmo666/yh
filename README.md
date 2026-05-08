# RPOW2 GPU Miner

Protocol-level RPOW2 miner for NVIDIA GPU servers.

The miner talks directly to `https://api.rpow2.com`, uses CUDA for SHA-256 nonce search, and runs a small API pipeline so the GPU can keep receiving new challenges without waiting for mint submission.

The current defaults are tuned for changing official API behavior: challenge fetching gets priority while the challenge buffer is low, then mint submission automatically gets more throughput once the buffer is healthy. Both API paths share adaptive backoff so `503`, SSL EOF, and connection reset errors do not trigger a retry storm.

## Files

- `install.sh`: one-command installer; prompts for `rpow_session`.
- `rpow2_gpu.py`: API protocol and pipeline controller.
- `rpow2_cuda_search.cu`: CUDA nonce search helper source.
- `build_cuda.sh`: compiles `/root/rpow2_cuda_search`.
- `rpow2_gpu_fleet.sh`: start/stop/status/log helper.

## Quick Start

Run as `root` on an NVIDIA GPU server:

```bash
git clone YOUR_REPO_URL /root/rpow2-gpu-miner
cd /root/rpow2-gpu-miner
bash install.sh
```

When prompted, paste only the `rpow_session` value, or paste a full cookie string containing `rpow_session=...`.

The installer will:

1. Copy scripts to `/root`.
2. Write `/root/.rpow2_cookie`.
3. Compile `/root/rpow2_cuda_search`.
4. Check `/me` and `/ledger`.
5. Run a small CUDA self-test.
6. Start the default pipeline miner.

## Defaults

Default runtime is speed-first:

```text
RPOW2_LANES=2
RPOW2_PROFILE=fast
RPOW2_TIMEOUT=12
RPOW2_RETRY_SLEEP=2
RPOW2_CHALLENGE_FAILURE_SLEEP=2
RPOW2_PREFETCH=256
RPOW2_FETCHERS=32
RPOW2_MINTERS=8
RPOW2_CHALLENGE_BACKOFF_MIN=0.5
RPOW2_CHALLENGE_BACKOFF_MAX=12
RPOW2_ADAPT_LOW_RATIO=0.25
RPOW2_ADAPT_HIGH_RATIO=0.75
RPOW2_ADAPT_MINT_TRIGGER=12
RPOW2_MINT_DEFER_RATIO=0.5
RPOW2_MINT_MAX_DEFER=15
RPOW2_ERROR_LOG_INTERVAL=5
```

Override when installing:

```bash
RPOW2_LANES=2 RPOW2_PREFETCH=128 RPOW2_FETCHERS=12 RPOW2_MINTERS=12 bash install.sh
```

Fast restart:

```bash
/root/rpow2_gpu_fleet.sh restart 2
```

Turbo restart for slow or unstable `/challenge`:

```bash
/root/rpow2_gpu_fleet.sh restart-turbo 2
```

Turbo profile uses high request pressure:

```text
RPOW2_TIMEOUT=6
RPOW2_RETRY_SLEEP=2
RPOW2_CHALLENGE_FAILURE_SLEEP=2
RPOW2_PREFETCH=1024
RPOW2_FETCHERS=128
RPOW2_MINTERS=24
RPOW2_CHALLENGE_BACKOFF_MAX=3
```

The scheduler automatically tilts:

```text
challenge_queue low      -> spend API pressure on /challenge
mint_backlog increasing  -> spend API pressure on /mint
challenge_queue healthy  -> keep mining while mint drains
```

If logs show many `SSL EOF`, `Connection reset`, or `HTTP 500`, lower API pressure:

```bash
/root/rpow2_gpu_fleet.sh restart-balanced 1
```

If the GPU is often waiting for challenges and API errors are low, increase challenge fetch capacity first:

```bash
RPOW2_PREFETCH=128 RPOW2_FETCHERS=12 RPOW2_MINTERS=8 /root/rpow2_gpu_fleet.sh restart 2
```

If the API is stable and mint backlog is growing, tilt toward mint:

```bash
RPOW2_PREFETCH=96 RPOW2_FETCHERS=6 RPOW2_MINTERS=16 RPOW2_MINT_DEFER_RATIO=0.25 /root/rpow2_gpu_fleet.sh restart 2
```

Solved mint jobs are persisted in `/root/rpow2_mints.sqlite3` before submission, so a restart can resume unsubmitted solutions.

Mint submission is retry-forever by default. Except for login failures such as `401/403`, failed `/mint` calls remain in `/root/rpow2_mints.sqlite3` and keep retrying until the API accepts them.

## Operations

```bash
/root/rpow2_gpu_fleet.sh count
/root/rpow2_gpu_fleet.sh status
/root/rpow2_gpu_fleet.sh balance
/root/rpow2_gpu_fleet.sh tail
/root/rpow2_gpu_fleet.sh stop-all
```

Fast kill if stop is slow:

```bash
pkill -TERM -f 'rpow2_gpu.py run'
pkill -TERM -f 'rpow2_cuda_search'
sleep 2
pkill -KILL -f 'rpow2_gpu.py run'
pkill -KILL -f 'rpow2_cuda_search'
rm -f /root/rpow2_gpu_fleet.pids
```

## Manual Build

```bash
chmod +x /root/build_cuda.sh /root/rpow2_gpu.py /root/rpow2_gpu_fleet.sh
/root/build_cuda.sh
python3 /root/rpow2_gpu.py preflight
/root/rpow2_cuda_search 00 20 --device 0 --progress-ms 1000
/root/rpow2_gpu_fleet.sh restart 2
```

## Publish To Git

From your local machine:

```bash
cd /Users/longmo/Documents/Playground/outputs/rpow2-gpu-miner
git init
git add .
git commit -m "Initial RPOW2 GPU miner"
git branch -M main
git remote add origin YOUR_REPO_URL
git push -u origin main
```
