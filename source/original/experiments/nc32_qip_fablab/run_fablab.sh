#!/usr/bin/env bash
# Luna: run from a dedicated copy of this release in a CUDA PyTorch venv.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:?Usage: bash run_fablab.sh /workspace/.../campaign [pilot|full]}"
profile="${2:-full}"
[[ "$profile" == pilot || "$profile" == full ]]
[[ "$out" = /* ]]
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
[[ "$CUDA_VISIBLE_DEVICES" != *,* ]]
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p "$out"
python="${QIP_PYTHON:-python}"
"$python" - <<'PY'
import sys
import torch, scipy, numpy
if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name(0):
    sys.exit("A100 CUDA device required; refusing fallback.")
free, total = torch.cuda.mem_get_info(0)
if free < .25 * total:
    sys.exit("Less than 25% VRAM free on selected GPU; wait before launching.")
print(torch.cuda.get_device_name(0), "free/total GiB:", free/2**30,total/2**30)
PY
df -h "$out"
exec 9>"$out/launch.lock"
flock -n 9 || { echo "Supervisor already owns this output directory." >&2; exit 73; }
nohup "$python" -u "$here/watchdog.py" --out "$out" --profile "$profile" --device cuda \
    --hours "${QIP_HOURS:-36}" --experiment-hours "${QIP_EXPERIMENT_HOURS:-9}" \
    --seed "${QIP_SEED:-42}" >>"$out/supervisor.log" 2>&1 </dev/null &
echo "watchdog PID $!; log $out/supervisor.log"
