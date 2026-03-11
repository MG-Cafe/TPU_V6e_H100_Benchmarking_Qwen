# Step-by-Step Reproduction Guide: Qwen3-32B Inference Benchmark on TPU v6e

This guide documents every exact command and step used to benchmark **Qwen3-32B** with **31,400-token input length** on **Google Cloud TPU v6e-8 (Trillium)** using **vLLM v0.13.0**.

**Recipe Reference:** https://github.com/AI-Hypercomputer/tpu-recipes/tree/main/inference/trillium/vLLM/Qwen3

---

## Prerequisites

- A GCP project with billing enabled
- `gcloud` CLI installed ([Install Guide](https://cloud.google.com/sdk/docs/install))
- A HuggingFace token with read access ([Get Token](https://huggingface.co/settings/tokens))
- Quota for TPU v6e in at least one zone

---

## Step 1: Authenticate and Set Up GCP Project

```bash
# Login with your GCP account
gcloud auth login <YOUR_GCP_ACCOUNT>

# Set the project
gcloud config set account <YOUR_GCP_ACCOUNT>
gcloud config set project <YOUR_GCP_PROJECT_ID>

# Verify
gcloud auth list
gcloud config get-value project
```

**Expected output:**
```
Credentialed Accounts
ACTIVE  ACCOUNT
*       <YOUR_GCP_ACCOUNT>
```

---

## Step 2: Enable Required APIs

```bash
# Enable Cloud TPU API
gcloud services enable tpu.googleapis.com --project <YOUR_GCP_PROJECT_ID>

# Enable IAP API (for SSH tunneling)
gcloud services enable iap.googleapis.com --project <YOUR_GCP_PROJECT_ID>
```

**Expected output:**
```
Operation "operations/..." finished successfully.
```

---

## Step 3: Install gcloud Alpha Component

The TPU commands require the `alpha` component:

```bash
gcloud components install alpha --quiet
```

---

## Step 4: Verify VPC Network and Subnet

Check for an existing VPC network with a subnet in your target zone:

```bash
# List networks
gcloud compute networks list --project <YOUR_GCP_PROJECT_ID>

# List subnets in the target region
gcloud compute networks subnets list --network=test --project <YOUR_GCP_PROJECT_ID> --filter="region:europe-west4"
```

**Our setup:**
```
NAME  REGION        NETWORK  RANGE          STACK_TYPE
test  europe-west4  test     10.164.0.0/20  IPV4_ONLY
```

If no network exists, create one:
```bash
gcloud compute networks create test --subnet-mode=auto --project <YOUR_GCP_PROJECT_ID>
```

---

## Step 5: Create Firewall Rules for SSH

```bash
# Allow SSH from IAP
gcloud compute firewall-rules create allow-ssh-iap \
    --project <YOUR_GCP_PROJECT_ID> \
    --network test \
    --direction INGRESS \
    --action ALLOW \
    --rules tcp:22 \
    --source-ranges 35.235.240.0/20 \
    --description "Allow SSH via IAP"

# Allow SSH from external (needed for TPU VM SSH)
gcloud compute firewall-rules create allow-ssh-external \
    --project <YOUR_GCP_PROJECT_ID> \
    --network test \
    --direction INGRESS \
    --action ALLOW \
    --rules tcp:22 \
    --source-ranges 0.0.0.0/0 \
    --description "Allow SSH from anywhere"
```

---

## Step 6: Create TPU v6e-8 VM

### Option A: Spot VM (recommended for cost savings)

```bash
gcloud alpha compute tpus tpu-vm create <YOUR_TPU_VM_NAME> \
    --type v6e --topology 2x4 \
    --project <YOUR_GCP_PROJECT_ID> --zone europe-west4-a \
    --version v2-alpha-tpuv6e \
    --network test --subnetwork test \
    --spot
```

### Option B: On-Demand VM

```bash
gcloud alpha compute tpus tpu-vm create qwen3-32b-bench \
    --type v6e --topology 2x4 \
    --project <YOUR_GCP_PROJECT_ID> --zone europe-west4-a \
    --version v2-alpha-tpuv6e \
    --network test --subnetwork test
```

### Option C: Queued Resource (DWS - if on-demand fails with capacity issues)

```bash
gcloud alpha compute tpus queued-resources create <YOUR_QR_ID> \
    --node-id qwen3-32b-bench \
    --project <YOUR_GCP_PROJECT_ID> --zone us-east5-b \
    --accelerator-type v6e-8 \
    --runtime-version v2-alpha-tpuv6e \
    --network test --subnetwork test
```

**Wait for the TPU to be ready:**
```bash
# Check status
gcloud alpha compute tpus tpu-vm list --project <YOUR_GCP_PROJECT_ID> --zone europe-west4-a

# Or describe for details
gcloud alpha compute tpus tpu-vm describe <YOUR_TPU_VM_NAME> \
    --project <YOUR_GCP_PROJECT_ID> --zone europe-west4-a \
    --format="value(state)"
```

**Expected output when ready:**
```
NAME                 ZONE            ACCELERATOR_TYPE  TYPE  TOPOLOGY  NETWORK  STATUS
<YOUR_TPU_VM_NAME>  europe-west4-a  v6e-8             V6E   2x4       test     READY
```

**TPU creation takes approximately 5-10 minutes.**

---

## Step 7: Pull the vLLM Docker Image on TPU VM

Set environment variables for convenience:
```bash
export TPU_NAME=<YOUR_TPU_VM_NAME>
export ZONE=europe-west4-a
export PROJECT=<YOUR_GCP_PROJECT_ID>
```

Pull the Docker image:
```bash
gcloud compute tpus tpu-vm ssh $TPU_NAME --project $PROJECT --zone=$ZONE --command="
    sudo docker pull vllm/vllm-tpu:latest 2>&1 | tail -10
"
```

**Expected output:**
```
Digest: sha256:50a035ce7c1e11be7286ee4afcba5f33c72a68e34325bc28d06fa649c44cd50a
Status: Downloaded newer image for vllm/vllm-tpu:latest
docker.io/vllm/vllm-tpu:latest
```

**Docker pull takes approximately 5-10 minutes** depending on network speed.

---

## Step 8: Start the vLLM Server

Start the vLLM server inside a Docker container with Qwen3-32B model:

```bash
gcloud compute tpus tpu-vm ssh $TPU_NAME --project $PROJECT --zone=$ZONE --command="
sudo docker run -d --rm --name vllm-server --privileged --net=host \
    -v /dev/shm:/dev/shm \
    --shm-size 200gb \
    -e HF_HOME=/dev/shm \
    -e HF_TOKEN=<YOUR_HF_TOKEN> \
    vllm/vllm-tpu:latest \
    vllm serve Qwen/Qwen3-32B \
        --seed 42 \
        --disable-log-requests \
        --gpu-memory-utilization 0.98 \
        --max-num-batched-tokens 2048 \
        --max-num-seqs 256 \
        --tensor-parallel-size 8 \
        --max-model-len 32768
"
```

**Key parameters explained:**
| Parameter | Value | Reason |
|---|---|---|
| `--tensor-parallel-size` | 8 | Use all 8 TPU chips |
| `--max-model-len` | 32768 | Must be ≥ 31400 (input) + 128 (output) = 31528 |
| `--max-num-batched-tokens` | 2048 | Chunked prefill batch size |
| `--max-num-seqs` | 256 | Max concurrent sequences |
| `--gpu-memory-utilization` | 0.98 | Use 98% of HBM for model + KV cache |
| `--shm-size` | 200gb | Shared memory for model download + weights |

**Expected output:** A Docker container ID, e.g.:
```
a935b8ef6515459536e7a356aa18a836095cca384058e861bd38d3c02086ba03
```

---

## Step 9: Wait for the Server to Be Ready

The server needs to:
1. Download the Qwen3-32B model weights (~60GB) from HuggingFace
2. Load and shard weights across 8 TPU chips
3. Compile/precompile model subgraphs for various input shapes

Monitor the logs:
```bash
gcloud compute tpus tpu-vm ssh $TPU_NAME --project $PROJECT --zone=$ZONE --command="
    sudo docker logs vllm-server 2>&1 | tail -20
"
```

**Key log milestones to watch for:**

1. **Model architecture resolved:**
   ```
   INFO ... Resolved architecture: Qwen3ForCausalLM
   INFO ... Using max model len 32768
   ```

2. **Model loaded into HBM:**
   ```
   INFO ... Init model | hbm=[(7.63, 31.25), ...]GiB
   INFO ... Memory statistics | total_hbm_limit_gb=249.97GiB | total_hbm_used_gb=61.06GiB | total_hbm_avail_gb=183.91GiB
   INFO ... GPU KV cache size: 753,280 tokens
   INFO ... Maximum concurrency for 32,768 tokens per request: 22.99x
   ```

3. **Precompilation (multiple steps):**
   ```
   INFO ... Precompile worker0 backbone --> {'num_tokens': 16}
   INFO ... Compilation finished in 9.28 [secs].
   ...
   INFO ... Precompile worker0 backbone --> {'num_tokens': 2048}
   INFO ... Compilation finished in X.XX [secs].
   ```

4. **Server ready (look for this):**
   ```
   INFO:     Started server process [1]
   INFO:     Waiting for application startup.
   INFO:     Application startup complete.
   INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
   ```

**Total server startup time: approximately 3-5 minutes** (after Docker image is already pulled).

You can also check for readiness with grep:
```bash
gcloud compute tpus tpu-vm ssh $TPU_NAME --project $PROJECT --zone=$ZONE --command="
    sudo docker logs vllm-server 2>&1 | grep -E 'Uvicorn|Application|startup'
"
```

---

## Step 10: Test the Server

Send a quick test request to verify the server is working:

```bash
gcloud compute tpus tpu-vm ssh $TPU_NAME --project $PROJECT --zone=$ZONE --command="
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
{
  "id": "cmpl-...",
  "object": "text_completion",
  "model": "Qwen/Qwen3-32B",
  "choices": [{
    "text": "1) I get to see the sun rise and 2) ...",
    "finish_reason": "length"
  }],
  "usage": {
    "prompt_tokens": 7,
    "total_tokens": 57,
    "completion_tokens": 50
  }
}
```

---

## Step 11: Install Benchmark Dependencies

```bash
gcloud compute tpus tpu-vm ssh $TPU_NAME --project $PROJECT --zone=$ZONE --command="
    sudo docker exec vllm-server pip install datasets 2>&1 | tail -3
"
```

---

## Step 12: Run the Benchmark

This is the main benchmark run with 31,400-token input length:

```bash
gcloud compute tpus tpu-vm ssh $TPU_NAME --project $PROJECT --zone=$ZONE --command="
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
```

**Benchmark parameters explained:**
| Parameter | Value | Reason |
|---|---|---|
| `--backend` | vllm | Use vLLM serving backend |
| `--model` | Qwen/Qwen3-32B | Model to benchmark |
| `--dataset-name` | random | Generate random input tokens |
| `--num-prompts` | 200 | Number of requests to send |
| `--random-input-len` | 31400 | Input length per request (~31.4K tokens) |
| `--random-output-len` | 128 | Output length per request |
| `--seed` | 100 | For reproducibility |

**Benchmark takes approximately 7-8 minutes** (200 prompts × ~2.22s/iteration).

---

## Step 13: Benchmark Results

**Expected output:**
```
============ Serving Benchmark Result ============
Successful requests:                     200
Failed requests:                         0
Benchmark duration (s):                  444.63
Total input tokens:                      6280000
Total generated tokens:                  25600
Request throughput (req/s):              0.45
Output token throughput (tok/s):         57.58
Peak output token throughput (tok/s):    269.00
Peak concurrent requests:                200.00
Total token throughput (tok/s):          14181.79
---------------Time to First Token----------------
Mean TTFT (ms):                          221157.94
Median TTFT (ms):                        221143.85
P99 TTFT (ms):                           437746.44
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          140.08
Median TPOT (ms):                        142.98
P99 TPOT (ms):                           143.47
---------------Inter-token Latency----------------
Mean ITL (ms):                           140.08
Median ITL (ms):                         138.96
P99 ITL (ms):                            207.16
==================================================
```

### Results Summary Table

| Metric | Value |
|---|---|
| Successful Requests | 200 |
| Failed Requests | 0 |
| Benchmark Duration | 444.63 s |
| Total Input Tokens | 6,280,000 |
| Total Generated Tokens | 25,600 |
| Request Throughput | 0.45 req/s |
| Output Token Throughput | 57.58 tok/s |
| Peak Output Token Throughput | 269.00 tok/s |
| Total Token Throughput | 14,181.79 tok/s |
| Mean TTFT | 221,157.94 ms |
| Median TTFT | 221,143.85 ms |
| P99 TTFT | 437,746.44 ms |
| Mean TPOT | 140.08 ms |
| Median TPOT | 142.98 ms |
| P99 TPOT | 143.47 ms |
| Mean ITL | 140.08 ms |
| Median ITL | 138.96 ms |
| P99 ITL | 207.16 ms |

### Engine-Level Metrics (from server logs)

| Metric | Value |
|---|---|
| Avg Prompt Throughput | ~15,698 tokens/s |
| Avg Generation Throughput | ~57.5 tokens/s |
| Concurrent Running Requests | ~10 |
| GPU KV Cache Usage | ~38.5% |

---

## Step 14: Cleanup

**Delete the TPU VM to stop charges:**

```bash
gcloud alpha compute tpus tpu-vm delete <YOUR_TPU_VM_NAME> \
    --project <YOUR_GCP_PROJECT_ID> --zone europe-west4-a --quiet
```

**Delete firewall rules (optional):**
```bash
gcloud compute firewall-rules delete allow-ssh-iap --project <YOUR_GCP_PROJECT_ID> --quiet
gcloud compute firewall-rules delete allow-ssh-external --project <YOUR_GCP_PROJECT_ID> --quiet
```

**Delete queued resources if any were created:**
```bash
gcloud alpha compute tpus queued-resources delete <YOUR_QR_ID> \
    --project <YOUR_GCP_PROJECT_ID> --zone us-east5-b --quiet --async
```

---

## Environment Configuration Reference

### Hardware Configuration

| Component | Specification |
|---|---|
| TPU Type | v6e-8 (Trillium) |
| Topology | 2x4 |
| Number of Chips | 8 |
| HBM per Chip | 31.25 GiB |
| Total HBM | 249.97 GiB |
| HBM Used by Model | 61.06 GiB |
| HBM Available for KV Cache | 183.91 GiB |
| Zone | europe-west4-a |
| VM Type | Spot (preemptible) |

### Software Configuration

| Component | Version |
|---|---|
| vLLM | 0.13.0 |
| Docker Image | vllm/vllm-tpu:latest |
| TPU Runtime | v2-alpha-tpuv6e |
| Model | Qwen/Qwen3-32B |
| Architecture | Qwen3ForCausalLM |
| Model Precision | bfloat16 |
| KV Cache Precision | fp8_e5m2 (auto on v6e) |

### vLLM Server Configuration

| Parameter | Value |
|---|---|
| tensor-parallel-size | 8 |
| max-model-len | 32768 |
| max-num-batched-tokens | 2048 |
| max-num-seqs | 256 |
| gpu-memory-utilization | 0.98 |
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

---

## Troubleshooting

### TPU VM Creation Fails with "No capacity"
- Try a different zone (europe-west4-a, us-east5-b, us-central2-b)
- Use `--spot` flag for spot VMs (higher availability)
- Use queued resources for guaranteed eventual allocation

### SSH Connection Fails
- Ensure firewall rules exist for SSH (port 22)
- Add `--source-ranges 0.0.0.0/0` for external SSH access
- Wait 1-2 minutes after TPU READY state for SSH to become available

### Docker Pull Fails
- The vLLM TPU image is ~20GB; ensure sufficient disk space
- Check internet connectivity from the TPU VM

### vLLM Server Fails to Start
- Check Docker logs: `sudo docker logs vllm-server`
- Ensure `max-model-len` fits within available HBM
- For 32B model with 32K context, v6e-8 (8 chips) is minimum

### Benchmark Reports High TTFT
- High TTFT is expected when `request-rate=inf` (all requests sent at once)
- The server queues requests and processes them in batches
- For realistic TTFT, use a finite request rate (e.g., `--request-rate 1`)

---

## Timeline of Actual Execution

| Time (PDT) | Step | Duration |
|---|---|---|
| 11:43 PM | Set GCP project and enabled TPU API | ~1 min |
| 11:43 PM | Created firewall rules | ~1 min |
| 11:53 PM | Created spot TPU v6e-8 in europe-west4-a | ~4 min |
| 11:57 PM | TPU VM reached READY state | - |
| 11:58 PM | Started SSH and Docker pull | ~5 min |
| 12:03 AM | Docker image pulled, started vLLM server | ~1 min |
| 12:03 AM | vLLM model download + load + compile | ~4 min |
| 12:07 AM | vLLM server ready (Application startup complete) | - |
| 12:08 AM | Tested server with sample request | ~1 min |
| 12:08 AM | Installed datasets, started benchmark | ~1 min |
| 12:09 AM | Benchmark running (200 prompts @ 31.4K input) | ~7.4 min |
| 12:16 AM | Benchmark complete, results collected | - |
| 12:17 AM | TPU VM deletion initiated | - |
| **Total** | **End-to-end** | **~34 minutes** |

---

*Report generated: March 11, 2026*
*GCP Project: <YOUR_GCP_PROJECT_ID>*
*Recipe reference: https://github.com/AI-Hypercomputer/tpu-recipes/tree/main/inference/trillium/vLLM/Qwen3*
