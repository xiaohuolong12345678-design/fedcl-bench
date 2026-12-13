#!/usr/bin/env bash
# Run from an isolated pilot checkout under the robot706 user's home.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
case "$PWD" in /home/chenxin/fedcl-osp-pilot.*) ;; *) exit 2 ;; esac
[ "$HOME" = /home/chenxin ] || exit 2
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
export TMPDIR="$PWD/tmp"
mkdir -p "$TMPDIR"
data="$HOME/fedcl-bench/data"
manifest_sha=${1:?frozen manifest SHA-256 required}

run_stage() {
    /usr/bin/python3 scripts/run_split_pilot.py "$1" --data "$data" --out evidence
}

if [[ ${2:-} == worker ]]; then
    actual=$(sha256sum evidence/manifest.json)
    [[ ${actual%% *} == "$manifest_sha" ]] || exit 2
    run_stage train
    run_stage test
    CUDA_VISIBLE_DEVICES='' run_stage verify
    printf 'Completed train, terminal test and verification.\n'
    exit 0
fi

exec 9>"$HOME/.fedcl-osp-pilot.lock"
flock -n 9
[ ! -e evidence/verified.json ]
[ -z "$(find evidence -mindepth 1 -maxdepth 1 -type d -print -quit)" ]

# Be more conservative than the free-memory threshold: take a GPU only when
# idle across consecutive checks and there are no other GPU jobs of this user.
idle_card() {
    local apps gpus uuid pid owner
    local -A busy=()
    apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits) || return 1
    gpus=$(nvidia-smi --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits) || return 1
    while IFS=', ' read -r uuid pid; do
        [[ -n $uuid ]] || continue
        [[ $uuid == GPU-* && $pid =~ ^[0-9]+$ ]] || return 1
        busy[$uuid]=1
        # A process can exit between nvidia-smi and this read. Wait for the
        # next sample rather than treating unknown ownership as clear.
        owner=$(awk '/^Uid:/ {print $2; found=1} END {exit !found}' "/proc/$pid/status" 2>/dev/null) || return 0
        [[ $owner != "$UID" ]] || return 0
    done <<< "$apps"
    while read -r uuid; do
        [[ -n $uuid ]] || continue
        if [[ ! ${busy[$uuid]+set} ]]; then
            printf '%s\n' "$uuid"
            break
        fi
    done < <(awk -F ', *' '$1 ~ /^GPU-/ && $2 >= 3200 && $3 ~ /^[0-9]+$/ && $3 <= 5 {print $2,$1}' <<< "$gpus" |
             sort -rn | awk '{print $2}')
}

printf '%s Waiting for one idle GPU; no job started.\n' "$(date -Is)"
deadline=$((SECONDS + 20 * 60))
gpu=''
while (( SECONDS < deadline )); do
    candidate=$(idle_card) || { printf 'Unable to read GPU occupancy.\n' >&2; exit 3; }
    if [[ -n $candidate ]]; then
        sleep 5
        current=$(idle_card) || { printf 'Unable to recheck GPU occupancy.\n' >&2; exit 3; }
        if [[ $current == "$candidate" ]]; then
            gpu=$candidate
            break
        fi
    fi
    sleep 30
done
[[ -n $gpu ]] || { printf '%s No idle GPU during the wait window.\n' "$(date -Is)"; exit 3; }
bytes=$(du -sb "$HOME" | cut -f1)
(( bytes <= 119 * 1024 * 1024 * 1024 )) || exit 3
awk 'NR==1 {exit !($1 < 50)}' /proc/loadavg
awk '/^MemAvailable:/ {ok=($2 > 104857600)} END {exit !ok}' /proc/meminfo
current=$(idle_card) || exit 3
[[ $current == "$gpu" ]] || { printf 'GPU occupancy changed before launch.\n' >&2; exit 3; }
export CUDA_VISIBLE_DEVICES="$gpu"
printf '%s Starting on %s, home_bytes=%s\n' "$(date -Is)" "$gpu" "$bytes"
(
    while sleep 1800; do
        date -Is
        nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader
        ps -u "$UID" -o pid=,rss=,comm=
    done
) >> evidence/resources.log 2>&1 &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
"$HOME/bin/run_limited.sh" fedcl-osp 12 --workers 1 -- bash scripts/launch_split_pilot.sh "$manifest_sha" worker
# The historical guard can return an ambiguous status when a child exits;
# evidence is required independently even when the shell reports success.
[ -s evidence/verified.json ]
