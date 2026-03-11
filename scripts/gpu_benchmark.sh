#!/bin/bash
# =============================================================================
# Qwen3-32B Benchmarking on NVIDIA H100 (A3 High, 4x GPUs)
# Usage: ./gpu_benchmark.sh
# =============================================================================
set -e

# ============ CONFIGURE THESE VARIABLES ============
export PROJECT_ID="${PROJECT_ID:-<YOUR_GCP_PROJECT_ID>}"
export ZONE="${ZONE:-us-east4-b}"
export VM_NAME="${VM_NAME:-qwen3-32b-gpu-bench}"
export NETWORK="${NETWORK:-default}"
export SUBNET="${SUBNET:-default}"
export HF_TOKEN="${HF_TOKEN:-<YOUR_HF_TOKEN>}"
export SSH_KEY="${SSH_KEY:-~/.ssh/google_compute_engine}"
export SSH_USER="${SSH_USER:-$(whoami)}"
export DOCKER_URI="vllm/vllm-openai:latest"
# ===================================================

echo "============================================"
echo "GPU H100×4 Benchmark: Qwen3-32B (31.4K input)"
echo "Project: $PROJECT_ID | Zone: $ZONE"
echo "============================================"

# Step 1: Create A3 High VM (spot, 4x H100)
echo "[Step 1] Creating A3 High VM (spot, 4x H100)..."
echo "  Scanning zones for availability..."
CREATED=false
for zone in $ZONE us-central1-a us-central1-b us-east4-a us-east4-b us-west1-b europe-west4-b asia-southeast1-c; do
    echo "  Trying $zone..."
    gcloud compute instances create $VM_NAME \
        --project $PROJECT_ID \
        --zone $zone \
        --machine-type a3-highgpu-4g \
        --network-interface network=$NETWORK,subnet=$SUBNET \
        --provisioning-model SPOT \
        --instance-termination-action DELETE \
        --image-family ubuntu-2204-lts \
        --image-project ubuntu-os-cloud \
        --boot-disk-size 200GB \
        --boot-disk-type pd-ssd \
        --maintenance-policy TERMINATE 2>&1 && {
        ZONE=$zone
        CREATED=true
        echo "  SUCCESS in $zone!"
        break
    }
done
$CREATED || { echo "Failed to create VM in any zone"; exit 1; }

# Get external IP
GPU_IP=$(gcloud compute instances describe $VM_NAME \
    --project $PROJECT_ID --zone $ZONE \
    --format="value(networkInterfaces[0].accessConfigs[0].natIP)" 2>&1)
echo "  VM IP: $GPU_IP"

SSH_CMD="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -i $SSH_KEY $SSH_USER@$GPU_IP"

# Step 2: Install NVIDIA drivers
echo "[Step 2] Installing NVIDIA drivers (takes ~5-10 min)..."
$SSH_CMD "
sudo apt-get update -qq
sudo apt-get install -y -qq software-properties-common
sudo add-apt-repository -y ppa:graphics-drivers/ppa
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq nvidia-driver-550
echo '=== NVIDIA driver installed ==='
"

# Step 3: Reboot
echo "[Step 3] Rebooting VM to load NVIDIA driver..."
$SSH_CMD "sudo reboot" 2>/dev/null || true
echo "  Waiting 60 seconds for reboot..."
sleep 60

# Verify nvidia-smi
echo "  Verifying GPUs..."
$SSH_CMD "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"

# Step 4: Install Docker + nvidia-container-toolkit
echo "[Step 4] Installing Docker + nvidia-container-toolkit..."
$SSH_CMD "
sudo apt-get install -y -qq docker.io
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
    sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list > /dev/null
sudo apt-get update -qq
sudo apt-get install -y -qq nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
echo '=== Docker + nvidia-container-toolkit installed ==='
"

# Step 5: Pull vLLM Docker image
echo "[Step 5] Pulling vLLM GPU Docker image (takes ~5-10 min)..."
$SSH_CMD "sudo docker pull ${DOCKER_URI} 2>&1 | tail -3"

# Step 6: Start vLLM server
echo "[Step 6] Starting vLLM server (TP=4, max-model-len=32768, enforce-eager)..."
$SSH_CMD "
sudo docker run -d --rm --name vllm-server --gpus all --net=host \
    -v /dev/shm:/dev/shm \
    --shm-size 200gb \
    -e HF_HOME=/dev/shm \
    -e HF_TOKEN=${HF_TOKEN} \
    -e PYTORCH_ALLOC_CONF=expandable_segments:True \
    ${DOCKER_URI} \
    Qwen/Qwen3-32B \
    --seed 42 \
    --gpu-memory-utilization 0.90 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 256 \
    --tensor-parallel-size 4 \
    --max-model-len 32768 \
    --enforce-eager
"

# Step 7: Wait for server to be ready
echo "[Step 7] Waiting for vLLM server to be ready..."
for i in $(seq 1 60); do
    sleep 30
    echo "  Checking readiness (attempt $i/60)..."
    RESULT=$($SSH_CMD "curl -s -o /dev/null -w '%{http_code}' http://localhost:8000/v1/models 2>/dev/null || echo 'not_ready'" 2>&1)
    if echo "$RESULT" | grep -q "200"; then
        echo "  Server is READY!"
        break
    fi
done

# Step 8: Install dependencies
echo "[Step 8] Installing benchmark dependencies..."
$SSH_CMD "sudo docker exec vllm-server pip install datasets 2>&1 | tail -2"

# Step 9: Run benchmark
echo "[Step 9] Running benchmark (200 prompts, 31.4K input, 128 output)..."
$SSH_CMD "
sudo docker exec vllm-server vllm bench serve \
    --backend vllm \
    --model 'Qwen/Qwen3-32B' \
    --dataset-name random \
    --num-prompts 200 \
    --random-input-len=31400 \
    --random-output-len=128 \
    --seed 100 2>&1
"

echo "============================================"
echo "Benchmark Complete!"
echo "============================================"

# Step 10: Cleanup
read -p "Delete GPU VM? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    gcloud compute instances delete $VM_NAME \
        --project $PROJECT_ID --zone $ZONE --quiet
    echo "GPU VM deleted."
fi
