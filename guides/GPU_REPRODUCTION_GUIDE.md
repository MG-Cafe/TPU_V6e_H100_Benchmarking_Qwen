# Step-by-Step Reproduction Guide: Qwen3-32B Inference Benchmark on NVIDIA H100 GPU (A3 High)

This guide documents every exact command and step used to benchmark **Qwen3-32B** with **31,400-token input length** on **4x NVIDIA H100 80GB (A3 High)** using **vLLM v0.17.0**.

---

## Prerequisites

- A GCP project with H100 GPU quota (GPUS_PER_GPU_FAMILY for NVIDIA_H100)
- `gcloud` CLI installed
- A HuggingFace token with read access
- SSH key pair at `~/.ssh/google_compute_engine`

---

## Step 1: Authenticate and Set Up GCP Project

```bash
# Login with your GCP account
gcloud auth login <YOUR_GCP_ACCOUNT>

# Set the project
gcloud config set account <YOUR_GCP_ACCOUNT>
gcloud config set project <YOUR_GPU_PROJECT_ID>

# Verify
gcloud auth list
gcloud config get-value project
```

---

## Step 2: Create A3 High Spot VM with 4x H100 GPUs

The A3 High `a3-highgpu-4g` machine type includes 4x NVIDIA H100 80GB GPUs.

> **Note:** H100 spot VMs are scarce. You may need to try multiple zones. The error message from GCP sometimes suggests zones with available capacity.

```bash
# Try creating in a zone with capacity
# Common zones: us-central1-a/b/c, us-east4-a/b, us-west1-a/b, europe-west4-b, asia-southeast1-c
gcloud compute instances create <YOUR_GPU_VM_NAME> \
    --project <YOUR_GPU_PROJECT_ID> \
    --zone us-east4-b \
    --machine-type a3-highgpu-4g \
    --network-interface network=default,subnet=default \
    --provisioning-model SPOT \
    --instance-termination-action DELETE \
    --image-family ubuntu-2204-lts \
    --image-project ubuntu-os-cloud \
    --boot-disk-size 200GB \
    --boot-disk-type pd-ssd \
    --maintenance-policy TERMINATE
```

**If the zone is out of capacity**, the error message may suggest a zone with availability:
```
message: A a3-highgpu-4g VM instance ... is currently unavailable in the us-east4-a zone.
Consider trying your request in the us-east4-b zone(s), which currently has capacity...
```

**Multi-zone scan script (try all zones automatically):**
```bash
for zone in us-central1-a us-central1-b us-central1-c us-east4-a us-east4-b \
            us-west1-a us-west1-b europe-west4-b asia-southeast1-c; do
    echo "Trying $zone..."
    gcloud compute instances create <YOUR_GPU_VM_NAME> \
        --project <YOUR_GPU_PROJECT_ID> \
        --zone $zone \
        --machine-type a3-highgpu-4g \
        --network-interface network=default,subnet=default \
        --provisioning-model SPOT \
        --instance-termination-action DELETE \
        --image-family ubuntu-2204-lts \
        --image-project ubuntu-os-cloud \
        --boot-disk-size 200GB \
        --boot-disk-type pd-ssd \
        --maintenance-policy TERMINATE 2>&1
    if [ $? -eq 0 ]; then
        echo "SUCCESS in $zone!"
        break
    fi
done
```

**Wait for VM to be RUNNING and note the external IP:**
```bash
gcloud compute instances describe <YOUR_GPU_VM_NAME> \
    --project <YOUR_GPU_PROJECT_ID> \
    --zone us-east4-b \
    --format="table(name,status,networkInterfaces[0].accessConfigs[0].natIP)"
```

**Our result:**
```
NAME                  STATUS   NAT_IP
<YOUR_GPU_VM_NAME>  RUNNING  <VM_EXTERNAL_IP>
```

---

## Step 3: SSH into the VM

```bash
# Set the VM IP (replace with your actual IP)
export GPU_IP=<VM_EXTERNAL_IP>

# Test SSH connection
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -i ~/.ssh/google_compute_engine <YOUR_USER>@$GPU_IP "echo 'Connected!' && uname -a"
```

**Expected output:**
```
Connected!
Linux qwen3-32b-gpu-bench 6.8.0-1048-gcp ... x86_64 GNU/Linux
```

> **Note:** If `gcloud compute ssh` fails with ECP Proxy errors (common with Google internal accounts), use direct SSH via the external IP as shown above.

---

## Step 4: Install NVIDIA Drivers

```bash
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -i ~/.ssh/google_compute_engine <YOUR_USER>@$GPU_IP "
# Add NVIDIA PPA and install driver 550
sudo apt-get update -qq
sudo apt-get install -y -qq software-properties-common
sudo add-apt-repository -y ppa:graphics-drivers/ppa
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq nvidia-driver-550
echo '=== NVIDIA driver installed ==='
"
```

**This takes approximately 5-10 minutes.**

---

## Step 5: Reboot to Load NVIDIA Driver

```bash
# Reboot the VM
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -i ~/.ssh/google_compute_engine <YOUR_USER>@$GPU_IP "sudo reboot"

# Wait 60 seconds for reboot
sleep 60

# Verify nvidia-smi works
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -i ~/.ssh/google_compute_engine <YOUR_USER>@$GPU_IP \
    "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"
```

**Expected output:**
```
NVIDIA H100 80GB HBM3, 81559 MiB
NVIDIA H100 80GB HBM3, 81559 MiB
NVIDIA H100 80GB HBM3, 81559 MiB
NVIDIA H100 80GB HBM3, 81559 MiB
```

---

## Step 6: Install Docker and NVIDIA Container Toolkit

```bash
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -i ~/.ssh/google_compute_engine <YOUR_USER>@$GPU_IP "
# Install Docker
sudo apt-get install -y -qq docker.io
echo '--- Docker installed ---'

# Install NVIDIA Container Toolkit
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
    sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list > /dev/null
sudo apt-get update -qq
sudo apt-get install -y -qq nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
echo '=== ALL INSTALLED ==='
nvidia-smi | head -15
"
```

**Expected output (last part):**
```
time="..." level=info msg="Wrote updated config to /etc/docker/daemon.json"
=== ALL INSTALLED ===
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.126.09             Driver Version: 580.126.09     CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
|   0  NVIDIA H100 80GB HBM3          Off |   00000000:04:00.0 Off |                    0 |
|   1  NVIDIA H100 80GB HBM3          Off |   00000000:05:00.0 Off |                    0 |
|   2  NVIDIA H100 80GB HBM3          Off |   00000000:06:00.0 Off |                    0 |
|   3  NVIDIA H100 80GB HBM3          Off |   00000000:07:00.0 Off |                    0 |
```

---

## Step 7: Pull the vLLM GPU Docker Image

```bash
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -i ~/.ssh/google_compute_engine <YOUR_USER>@$GPU_IP \
    "sudo docker pull vllm/vllm-openai:latest 2>&1 | tail -5"
```

**This takes approximately 5-10 minutes.**

**Expected output:**
```
Digest: sha256:2296a2a7e1ce1dc59c6577ba5900f4e9910b76c4a0cb134833a8137f92404dfa
Status: Downloaded newer image for vllm/vllm-openai:latest
docker.io/vllm/vllm-openai:latest
```

---

## Step 8: Start the vLLM Server

> **IMPORTANT:** Use `--enforce-eager` to prevent CUDA OOM during graph capture. Use `--gpu-memory-utilization 0.90` (not 0.98) to leave headroom for PyTorch overhead.

```bash
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -i ~/.ssh/google_compute_engine <YOUR_USER>@$GPU_IP "
sudo docker run -d --rm --name vllm-server --gpus all --net=host \
    -v /dev/shm:/dev/shm \
    --shm-size 200gb \
    -e HF_HOME=/dev/shm \
    -e HF_TOKEN=<YOUR_HF_TOKEN> \
    -e PYTORCH_ALLOC_CONF=expandable_segments:True \
    vllm/vllm-openai:latest \
    Qwen/Qwen3-32B \
    --seed 42 \
    --gpu-memory-utilization 0.90 \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 256 \
    --tensor-parallel-size 4 \
    --max-model-len 32768 \
    --enforce-eager
"
```

**Key parameters:**
| Parameter | Value | Reason |
|---|---|---|
| `Qwen/Qwen3-32B` | positional arg | Model name (v0.17 uses positional, not --model) |
| `--tensor-parallel-size` | 4 | Use all 4 H100 GPUs |
| `--max-model-len` | 32768 | Same as TPU benchmark |
| `--max-num-batched-tokens` | 2048 | Same as TPU benchmark |
| `--max-num-seqs` | 256 | Same as TPU benchmark |
| `--gpu-memory-utilization` | 0.90 | Lower than TPU (0.98) to prevent OOM during graph capture |
| `--enforce-eager` | flag | Disable CUDA graphs to prevent OOM |
| `--shm-size` | 200gb | Shared memory for model weights |

**Expected output:** Container ID:
```
345082282b747788713460064198a74a0d8b1e24898ce2b666650997a99076d6
```

---

## Step 9: Wait for the Server to Be Ready

Monitor the server logs:

```bash
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -i ~/.ssh/google_compute_engine <YOUR_USER>@$GPU_IP \
    "sudo docker logs vllm-server 2>&1 | tail -15"
```

**Key milestones to watch for:**

1. **Model weights loaded:**
   ```
   Loading safetensors checkpoint shards: 100% Completed | 17/17
   Loading weights took 5.34 seconds
   Model loading took 15.27 GiB memory and 5.946534 seconds
   ```

2. **KV cache initialized:**
   ```
   Available KV cache memory: 54.77 GiB
   GPU KV cache size: 897,312 tokens
   Maximum concurrency for 32,768 tokens per request: 27.38x
   ```

3. **Server ready:**
   ```
   INFO:     Waiting for application startup.
   INFO:     Application startup complete.
   ```

**Server startup takes approximately 2-3 minutes** (model weights are cached in /dev/shm after first download).

**Check readiness with curl:**
```bash
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -i ~/.ssh/google_compute_engine <YOUR_USER>@$GPU_IP \
    "curl -s http://localhost:8000/v1/models | head -3"
```

---

## Step 10: Test the Server

```bash
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -i ~/.ssh/google_compute_engine <YOUR_USER>@$GPU_IP "
curl -s http://localhost:8000/v1/completions \
    -H 'Content-Type: application/json' \
    -d '{
        \"model\": \"Qwen/Qwen3-32B\",
        \"prompt\": \"I love the mornings, because \",
        \"max_tokens\": 50,
        \"temperature\": 0
    }'
"
```

**Expected output:**
```json
{"id":"cmpl-...","object":"text_completion","model":"Qwen/Qwen3-32B",
 "choices":[{"text":"...","finish_reason":"length"}],
 "usage":{"prompt_tokens":7,"total_tokens":57,"completion_tokens":50}}
```

---

## Step 11: Install Benchmark Dependencies

```bash
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -i ~/.ssh/google_compute_engine <YOUR_USER>@$GPU_IP \
    "sudo docker exec vllm-server pip install datasets 2>&1 | tail -2"
```

---

## Step 12: Run the Benchmark

This runs the identical benchmark as the TPU v6e test:

```bash
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -i ~/.ssh/google_compute_engine <YOUR_USER>@$GPU_IP "
sudo docker exec vllm-server vllm bench serve \
    --backend vllm \
    --model 'Qwen/Qwen3-32B' \
    --dataset-name random \
    --num-prompts 200 \
    --random-input-len=31400 \
    --random-output-len=128 \
    --seed 100 2>&1
"
```

**Benchmark takes approximately 6 minutes** (200 prompts × ~1.80s/iteration).

---

## Step 13: Benchmark Results

**Expected output:**
```
============ Serving Benchmark Result ============
Successful requests:                     200
Failed requests:                         0
Benchmark duration (s):                  366.39
Total input tokens:                      6280000
Total generated tokens:                  25600
Request throughput (req/s):              0.55
Output token throughput (tok/s):         69.87
Peak output token throughput (tok/s):    260.00
Peak concurrent requests:                200.00
Total token throughput (tok/s):          17210.03
---------------Time to First Token----------------
Mean TTFT (ms):                          184728.97
Median TTFT (ms):                        184847.35
P99 TTFT (ms):                           359749.43
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          114.77
Median TPOT (ms):                        115.74
P99 TPOT (ms):                           154.03
---------------Inter-token Latency----------------
Mean ITL (ms):                           114.77
Median ITL (ms):                         116.43
P99 ITL (ms):                            145.09
==================================================
```

---

## Step 14: Cleanup

```bash
# Delete the VM to stop charges
gcloud compute instances delete <YOUR_GPU_VM_NAME> \
    --project <YOUR_GPU_PROJECT_ID> \
    --zone us-east4-b --quiet
```

---

## Environment Configuration Reference

### Hardware

| Component | Specification |
|---|---|
| Machine Type | a3-highgpu-4g |
| GPU | 4x NVIDIA H100 80GB HBM3 |
| GPU Memory per Card | 81,559 MiB (79.18 GiB usable) |
| Total GPU Memory | 326.24 GiB |
| NVIDIA Driver | 580.126.09 |
| CUDA Version | 13.0 |
| Zone | us-east4-b |
| VM Type | Spot (preemptible) |
| Boot Disk | 200 GB pd-ssd |
| OS | Ubuntu 22.04 LTS |

### Software

| Component | Version |
|---|---|
| vLLM | 0.17.0 |
| Docker Image | vllm/vllm-openai:latest |
| Python | 3.12 |
| PyTorch | with CUDA 13.0 |
| Model | Qwen/Qwen3-32B |
| Model Precision | bfloat16 |
| KV Cache Dtype | auto |

### vLLM Server Configuration

| Parameter | Value |
|---|---|
| tensor-parallel-size | 4 |
| max-model-len | 32768 |
| max-num-batched-tokens | 2048 |
| max-num-seqs | 256 |
| gpu-memory-utilization | 0.90 |
| enforce-eager | True (no CUDA graphs) |
| seed | 42 |
| chunked-prefill | enabled (automatic) |

### Benchmark Configuration

| Parameter | Value |
|---|---|
| backend | vllm |
| dataset-name | random |
| num-prompts | 200 |
| random-input-len | 31400 |
| random-output-len | 128 |
| request-rate | ∞ (inf) |
| seed | 100 |

### Pricing

| Component | Value |
|---|---|
| On-demand price per GPU/hr | $11.06 |
| Number of GPUs | 4 |
| Total on-demand cost per hour | $44.24 |

---

## Troubleshooting

### VM Creation: "ZONE_RESOURCE_POOL_EXHAUSTED"
- Try different zones. Check the error message for suggested zones with capacity.
- Use the multi-zone scan script from Step 2.
- Try at different times of day (off-peak hours have better availability).

### SSH: "ECP Proxy Error"
- Common with Google internal accounts using Enterprise Certificate Proxy.
- Use direct SSH via external IP instead of `gcloud compute ssh`.
- Command: `ssh -i ~/.ssh/google_compute_engine emgi@<EXTERNAL_IP>`

### vLLM: "CUDA out of memory" during CUDA graph capture
- Add `--enforce-eager` flag to disable CUDA graphs.
- Lower `--gpu-memory-utilization` to 0.85 or 0.90.
- Set `PYTORCH_ALLOC_CONF=expandable_segments:True`.

### vLLM: "unrecognized arguments: --disable-log-requests"
- vLLM v0.17.0 removed `--disable-log-requests`. Simply omit this flag.
- Model must be passed as positional argument, not `--model` flag.

### vLLM: "/workspace/vllm: No such file or directory"
- The GPU Docker image (`vllm/vllm-openai`) has different layout than TPU image.
- `vllm bench serve` command is available directly without `cd /workspace/vllm`.

---

## Timeline of Actual Execution

| Time (PDT) | Step | Duration |
|---|---|---|
| 12:36 AM | Created A3 High spot VM (zone scan) | ~3 min |
| 12:39 AM | SSH connected via external IP | ~1 min |
| 12:40 AM | Started NVIDIA driver installation | ~8 min |
| 12:48 AM | Rebooted VM for driver loading | ~1 min |
| 12:49 AM | Installed Docker + nvidia-container-toolkit | ~1 min |
| 12:50 AM | Pulled vLLM GPU Docker image | ~3 min |
| 12:53 AM | Started vLLM server (with debugging) | ~10 min |
| 01:04 AM | Server ready with --enforce-eager | ~2 min |
| 01:06 AM | Installed datasets, started benchmark | ~1 min |
| 01:06 AM | Benchmark running (200 prompts @ 31.4K) | ~6.1 min |
| 01:12 AM | Benchmark complete, results collected | - |
| 01:13 AM | VM deletion initiated | - |
| **Total** | **End-to-end** | **~37 minutes** |

---

*Report generated: March 11, 2026*
*GCP Project: <YOUR_GPU_PROJECT_ID>*
*Zone: us-east4-b*
