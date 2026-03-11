#!/bin/bash
# =============================================================================
# Qwen3-32B Benchmarking on TPU v6e-8 (Trillium)
# Usage: ./tpu_benchmark.sh
# =============================================================================
set -e

# ============ CONFIGURE THESE VARIABLES ============
export PROJECT_ID="${PROJECT_ID:-<YOUR_GCP_PROJECT_ID>}"
export ZONE="${ZONE:-europe-west4-a}"
export TPU_NAME="${TPU_NAME:-qwen3-32b-bench}"
export NETWORK="${NETWORK:-default}"
export SUBNET="${SUBNET:-default}"
export HF_TOKEN="${HF_TOKEN:-<YOUR_HF_TOKEN>}"
export DOCKER_URI="vllm/vllm-tpu:latest"
# ===================================================

echo "============================================"
echo "TPU v6e-8 Benchmark: Qwen3-32B (31.4K input)"
echo "Project: $PROJECT_ID | Zone: $ZONE"
echo "============================================"

# Step 1: Enable TPU API
echo "[Step 1] Enabling TPU API..."
gcloud services enable tpu.googleapis.com --project $PROJECT_ID

# Step 2: Create TPU VM (spot)
echo "[Step 2] Creating TPU v6e-8 VM (spot)..."
gcloud alpha compute tpus tpu-vm create $TPU_NAME \
    --type v6e --topology 2x4 \
    --project $PROJECT_ID --zone $ZONE \
    --version v2-alpha-tpuv6e \
    --network $NETWORK --subnetwork $SUBNET \
    --spot || {
    echo "On-demand failed. Trying queued resource..."
    gcloud alpha compute tpus queued-resources create ${TPU_NAME}-qr \
        --node-id $TPU_NAME \
        --project $PROJECT_ID --zone $ZONE \
        --accelerator-type v6e-8 \
        --runtime-version v2-alpha-tpuv6e \
        --network $NETWORK --subnetwork $SUBNET
    echo "Waiting for queued resource to become ACTIVE..."
    while true; do
        STATE=$(gcloud alpha compute tpus queued-resources describe ${TPU_NAME}-qr \
            --project $PROJECT_ID --zone $ZONE --format="value(state.state)" 2>&1)
        echo "$(date): State=$STATE"
        [ "$STATE" = "ACTIVE" ] && break
        [ "$STATE" = "FAILED" ] && { echo "FAILED!"; exit 1; }
        sleep 60
    done
}

# Step 3: Pull Docker image
echo "[Step 3] Pulling vLLM TPU Docker image..."
gcloud compute tpus tpu-vm ssh $TPU_NAME --project $PROJECT_ID --zone=$ZONE --command="
    sudo docker pull ${DOCKER_URI}
"

# Step 4: Start vLLM server
echo "[Step 4] Starting vLLM server (TP=8, max-model-len=32768)..."
gcloud compute tpus tpu-vm ssh $TPU_NAME --project $PROJECT_ID --zone=$ZONE --command="
sudo docker run -d --rm --name vllm-server --privileged --net=host \
    -v /dev/shm:/dev/shm \
    --shm-size 200gb \
    -e HF_HOME=/dev/shm \
    -e HF_TOKEN=${HF_TOKEN} \
    ${DOCKER_URI} \
    vllm serve Qwen/Qwen3-32B \
        --seed 42 \
        --disable-log-requests \
        --gpu-memory-utilization 0.98 \
        --max-num-batched-tokens 2048 \
        --max-num-seqs 256 \
        --tensor-parallel-size 8 \
        --max-model-len 32768
"

# Step 5: Wait for server to be ready
echo "[Step 5] Waiting for vLLM server to be ready..."
for i in $(seq 1 60); do
    sleep 30
    echo "  Checking readiness (attempt $i/60)..."
    RESULT=$(gcloud compute tpus tpu-vm ssh $TPU_NAME --project $PROJECT_ID --zone=$ZONE --command="
        curl -s -o /dev/null -w '%{http_code}' http://localhost:8000/v1/models 2>/dev/null || echo 'not_ready'
    " 2>&1)
    if echo "$RESULT" | grep -q "200"; then
        echo "  Server is READY!"
        break
    fi
done

# Step 6: Install dependencies
echo "[Step 6] Installing benchmark dependencies..."
gcloud compute tpus tpu-vm ssh $TPU_NAME --project $PROJECT_ID --zone=$ZONE --command="
    sudo docker exec vllm-server pip install datasets 2>&1 | tail -2
"

# Step 7: Run benchmark
echo "[Step 7] Running benchmark (200 prompts, 31.4K input, 128 output)..."
gcloud compute tpus tpu-vm ssh $TPU_NAME --project $PROJECT_ID --zone=$ZONE --command="
    sudo docker exec vllm-server bash -c '
        cd /workspace/vllm && \
        vllm bench serve \
            --backend vllm \
            --model \"Qwen/Qwen3-32B\" \
            --dataset-name random \
            --num-prompts 200 \
            --random-input-len=31400 \
            --random-output-len=128 \
            --seed 100 2>&1
    '
"

echo "============================================"
echo "Benchmark Complete!"
echo "============================================"

# Step 8: Cleanup
read -p "Delete TPU VM? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    gcloud alpha compute tpus tpu-vm delete $TPU_NAME \
        --project $PROJECT_ID --zone $ZONE --quiet
    echo "TPU VM deleted."
fi
