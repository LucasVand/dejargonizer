#!/bin/sh
set -eu

if [ "$#" -eq 0 ]; then
    set -- 0 1 2 3
fi
if [ "$#" -ne 4 ]; then
    printf 'Usage: %s [GPU1 GPU2 GPU3 GPU4]\n' "$0" >&2
    exit 2
fi
if ! command -v ollama >/dev/null 2>&1 || ! command -v nvidia-smi >/dev/null 2>&1; then
    printf 'Install Ollama and NVIDIA drivers with nvidia-smi before running this launcher.\n' >&2
    exit 1
fi

port=${OLLAMA_FIRST_PORT:-11434}
case "$port" in
    0*|*[!0-9]*|??????*)
        printf 'OLLAMA_FIRST_PORT must be a port number without leading zeros.\n' >&2
        exit 2
        ;;
esac
if [ "$port" -lt 1 ] || [ "$port" -gt 65532 ]; then
    printf 'OLLAMA_FIRST_PORT must be between 1 and 65532.\n' >&2
    exit 2
fi

devices=""
for gpu do
    case "$gpu" in
        ''|*[!0-9]*) printf 'Invalid NVIDIA GPU index: %s\n' "$gpu" >&2; exit 2 ;;
    esac
    if ! uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader); then
        printf 'Could not find NVIDIA GPU %s. Check the indices with nvidia-smi -L.\n' "$gpu" >&2
        exit 1
    fi
    case "$uuid" in
        GPU-*) ;;
        *) printf 'Could not get a UUID for NVIDIA GPU %s.\n' "$gpu" >&2; exit 1 ;;
    esac
    case "$devices" in
        *"=$uuid "*) printf 'GPU %s was selected more than once.\n' "$gpu" >&2; exit 2 ;;
    esac
    devices="$devices$gpu=$uuid "
done

mkdir -p ./ollama
for device in $devices; do
    gpu=${device%%=*}
    uuid=${device#*=}
    host="127.0.0.1:$port"
    log_prefix="./ollama/gpu-$gpu-pid-"
    # Restrict GPU visibility and reduce the KV cache's VRAM footprint.
    nohup sh -c '
        exec env CUDA_VISIBLE_DEVICES="$2" OLLAMA_VULKAN=0 \
            GGML_VK_VISIBLE_DEVICES=-1 OLLAMA_SCHED_SPREAD=0 \
            OLLAMA_FLASH_ATTENTION="${OLLAMA_FLASH_ATTENTION:-1}" \
            OLLAMA_KV_CACHE_TYPE="${OLLAMA_KV_CACHE_TYPE:-q8_0}" \
            OLLAMA_HOST="$3" ollama serve >>"$1$$.log" 2>&1
    ' sh "$log_prefix" "$uuid" "$host" </dev/null >/dev/null 2>&1 &
    pid=$!
    printf 'GPU %s (%s)  http://%s  PID %s  %s\n' "$gpu" "$uuid" "$host" "$pid" "$log_prefix$pid.log"
    port=$((port + 1))
done
