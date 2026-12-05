#!/bin/sh
# Read-only observations with per-check status and bounded runtime.
export LC_ALL=C
if ! command -v timeout >/dev/null 2>&1; then
    echo 'COLLECTION_ERROR: timeout utility unavailable'
    exit 2
fi
check() {
    label=$1
    shift
    printf '\nBEGIN %s\n' "$label"
    timeout 20 "$@"
    status=$?
    if [ "$status" -ne 0 ]; then collection_failed=1; fi
    printf 'END %s status=%s\n' "$label" "$status"
}
collection_failed=0
check timestamp date -u
check hostname hostname
case "${1:-devices}" in
devices)
if command -v npu-smi >/dev/null 2>&1; then
    check ascend_devices npu-smi info
    check ascend_driver cat /usr/local/Ascend/driver/version.info
fi
if command -v nvidia-smi >/dev/null 2>&1; then
    check nvidia_devices nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu --format=csv
    check nvidia_processes nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
fi
if ! command -v npu-smi >/dev/null 2>&1 && ! command -v nvidia-smi >/dev/null 2>&1; then
    echo 'UNVERIFIED: no supported device utility in PATH'
    collection_failed=1
fi
    ;;
network)
    check interfaces ip -br address
    check routes ip route
    check listeners ss -Hlntp
    ;;
memory)
    check memory awk '/^(MemTotal|MemAvailable|Shmem|SwapFree|SwapTotal|Mlocked|Unevictable):/' /proc/meminfo
    check shared_memory_capacity df -h /dev/shm
    check shared_memory_inodes df -i /dev/shm
    check shared_memory_segments ipcs -m
    check processes ps -eo pid,ppid,user,comm,rss --sort=-rss
    check swap_activity vmstat 1 3
    check recent_oom journalctl -k --since '1 hour ago' --no-pager -g 'oom|Out of memory|Killed process' -n 20
    ;;
config)
    check containers docker ps --format '{{.Names}} {{.Image}} {{.Status}}'
    ;;
*)
    echo 'Usage: sh snapshot.sh devices|network|memory|config'
    exit 2
    ;;
esac
exit "$collection_failed"
