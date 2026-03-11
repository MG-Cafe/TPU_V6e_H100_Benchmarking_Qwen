# Qwen3-32B Inference Benchmark: TPU v6e vs NVIDIA H100

Apple-to-apple inference benchmarking of **Qwen3-32B** on **Google Cloud TPU v6e (Trillium)** vs **NVIDIA H100 80GB (A3 High)** using **vLLM**, with long-context workload (31.4K input tokens).

## 📊 Key Results

| Metric | TPU v6e-8 | GPU H100×4 | Winner |
|---|---|---|---|
| **Output tok/s** | 57.58 | 69.87 | 🏆 GPU (+21%) |
| **Mean TPOT (ms)** | 140.08 | 114.77 | 🏆 GPU (-18%) |
| **P99 TPOT (ms)** | 143.47 | 154.03 | 🏆 TPU (-7%) |
| **Total tok/s** | 14,181.79 | 17,210.03 | 🏆 GPU (+21%) |
| **Cost/hour** | $21.60 | $44.24 | 🏆 TPU (-51%) |
| **Output tok/s per $/hr** | 2.67 | 1.58 | 🏆 TPU (+69%) |
| **Cost per 1M output tokens** | $104.30 | $175.92 | 🏆 TPU (-41%) |

**Bottom Line:** GPU wins on raw performance (+21%), TPU wins on price-performance (+69%).

---

## 📁 Repository Structure

```
├── README.md                      # This file
├── results/
│   ├── TPU_BENCHMARK_REPORT.md    # TPU v6e detailed benchmark results + pricing
│   └── GPU_BENCHMARK_REPORT.md    # GPU H100 vs TPU side-by-side comparison
├── guides/
│   ├── TPU_REPRODUCTION_GUIDE.md  # Step-by-step TPU benchmark reproduction
│   └── GPU_REPRODUCTION_GUIDE.md  # Step-by-step GPU benchmark reproduction
└── scripts/
    ├── tpu_benchmark.sh           # Automated TPU benchmark script
    └── gpu_benchmark.sh           # Automated GPU benchmark script
```

---

## 🔧 Prerequisites

- **GCP Account** with billing enabled
- **gcloud CLI** installed ([Install Guide](https://cloud.google.com/sdk/docs/install))
- **HuggingFace Token** with read access ([Get Token](https://huggingface.co/settings/tokens))
- **GCP Quotas:**
  - TPU: v6e quota in your target region
  - GPU: `GPUS_PER_GPU_FAMILY` quota for NVIDIA_H100 (at least 4 GPUs)

---

## 🚀 Quick Start

### TPU v6e Benchmark

```bash
# 1. Set your variables
export PROJECT_ID=<YOUR_GCP_PROJECT_ID>
export ZONE=europe-west4-a  # or any zone with v6e availability
export HF_TOKEN=<YOUR_HF_TOKEN>

# 2. Enable APIs
gcloud services enable tpu.googleapis.com --project $PROJECT_ID

# 3. Create TPU VM (spot)
gcloud alpha compute tpus tpu-vm create qwen3-bench \
    --type v6e --topology 2x4 \
    --project $PROJECT_ID --zone $ZONE \
    --version v2-alpha-tpuv6e \
    --network <YOUR_NETWORK> --subnetwork <YOUR_SUBNET> --spot

# 4. Pull Docker & start server
gcloud compute tpus tpu-vm ssh qwen3-bench --project $PROJECT_ID --zone=$ZONE --command="
    sudo docker pull vllm/vllm-tpu:latest && \
    sudo docker run -d --rm --name vllm-server --privileged --net=host \
        -v /dev/shm:/dev/shm --shm-size 200gb \
        -e HF_HOME=/dev/shm -e HF_TOKEN=$HF_TOKEN \
        vllm/vllm-tpu:latest \
        vllm serve Qwen/Qwen3-32B \
            --seed 42 --disable-log-requests \
            --gpu-memory-utilization 0.98 \
            --max-num-batched-tokens 2048 --max-num-seqs 256 \
            --tensor-parallel-size 8 --max-model-len 32768
"

# 5. Wait for server ready, then run benchmark
gcloud compute tpus tpu-vm ssh qwen3-bench --project $PROJECT_ID --zone=$ZONE --command="
    sudo docker exec vllm-server pip install datasets && \
    sudo docker exec vllm-server bash -c '
        cd /workspace/vllm && vllm bench serve \
            --backend vllm --model \"Qwen/Qwen3-32B\" \
            --dataset-name random --num-prompts 200 \
            --random-input-len=31400 --random-output-len=128 --seed 100
    '
"
```

### GPU H100 Benchmark

```bash
# 1. Set your variables
export PROJECT_ID=<YOUR_GCP_PROJECT_ID>
export ZONE=us-east4-b  # or any zone with A3 High availability
export HF_TOKEN=<YOUR_HF_TOKEN>

# 2. Create A3 High VM (spot, 4x H100)
gcloud compute instances create qwen3-gpu-bench \
    --project $PROJECT_ID --zone $ZONE \
    --machine-type a3-highgpu-4g \
    --network-interface network=default,subnet=default \
    --provisioning-model SPOT --instance-termination-action DELETE \
    --image-family ubuntu-2204-lts --image-project ubuntu-os-cloud \
    --boot-disk-size 200GB --boot-disk-type pd-ssd \
    --maintenance-policy TERMINATE

# 3. Install NVIDIA drivers, Docker, nvidia-container-toolkit (see GPU guide)
# 4. Reboot and verify nvidia-smi shows 4x H100
# 5. Pull Docker & start server
ssh emgi@<VM_IP> "
    sudo docker run -d --rm --name vllm-server --gpus all --net=host \
        -v /dev/shm:/dev/shm --shm-size 200gb \
        -e HF_HOME=/dev/shm -e HF_TOKEN=$HF_TOKEN \
        -e PYTORCH_ALLOC_CONF=expandable_segments:True \
        vllm/vllm-openai:latest \
        Qwen/Qwen3-32B \
        --seed 42 --gpu-memory-utilization 0.90 \
        --max-num-batched-tokens 2048 --max-num-seqs 256 \
        --tensor-parallel-size 4 --max-model-len 32768 --enforce-eager
"

# 6. Wait for server ready, then run benchmark
ssh emgi@<VM_IP> "
    sudo docker exec vllm-server pip install datasets && \
    sudo docker exec vllm-server vllm bench serve \
        --backend vllm --model 'Qwen/Qwen3-32B' \
        --dataset-name random --num-prompts 200 \
        --random-input-len=31400 --random-output-len=128 --seed 100
"
```

For detailed step-by-step instructions, see:
- [TPU Reproduction Guide](guides/TPU_REPRODUCTION_GUIDE.md)
- [GPU Reproduction Guide](guides/GPU_REPRODUCTION_GUIDE.md)

---

## 📋 Benchmark Configuration

Both benchmarks used **identical workload parameters**:

| Parameter | Value |
|---|---|
| **Model** | Qwen/Qwen3-32B (bfloat16) |
| **Serving Framework** | vLLM |
| **Dataset** | random |
| **Number of Prompts** | 200 |
| **Input Length** | 31,400 tokens |
| **Output Length** | 128 tokens |
| **Request Rate** | ∞ (all at once) |
| **Max Model Length** | 32,768 |
| **Max Num Batched Tokens** | 2,048 |
| **Max Num Seqs** | 256 |
| **Seed (server)** | 42 |
| **Seed (benchmark)** | 100 |

---

## 🖥️ Hardware Configuration

| Specification | TPU v6e-8 | GPU H100×4 |
|---|---|---|
| **Accelerator** | TPU v6e (Trillium) | NVIDIA H100 80GB HBM3 |
| **Count** | 8 chips | 4 GPUs |
| **Memory/Chip** | 31.25 GiB | 80 GiB |
| **Total Memory** | 249.97 GiB | 326.24 GiB |
| **Model Memory** | 61.06 GiB | 61.08 GiB |
| **KV Cache** | 753,280 tokens | 897,312 tokens |
| **Tensor Parallelism** | 8 | 4 |
| **VM Type** | Spot | Spot |

---

## 📊 Detailed Results

### TPU v6e-8 Results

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

### GPU H100×4 Results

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

## 💰 Pricing & Cost Efficiency

| Metric | TPU v6e-8 | GPU H100×4 |
|---|---|---|
| **Price/chip(GPU)/hr** | $2.70 | $11.06 |
| **Total cost/hr** | $21.60 | $44.24 |
| **Output tok/s per $/hr** | **2.67** | 1.58 |
| **Cost per 1M output tokens** | **$104.30** | $175.92 |
| **Cost per request** | **$0.0133** | $0.0226 |

---

## ⚠️ Caveats

1. **vLLM versions differ**: TPU used v0.13.0 vs GPU v0.17.0
2. **CUDA Graphs disabled on GPU**: `--enforce-eager` was required due to OOM during graph capture
3. **Memory utilization**: TPU used 0.98 vs GPU 0.90
4. **Different accelerator counts**: 8 TPU chips vs 4 H100 GPUs (comparable total memory)
5. **KV cache dtype**: TPU auto-uses fp8_e5m2; GPU uses auto (likely bf16)

---

## 📚 References

- [TPU Recipes - Qwen3 vLLM](https://github.com/AI-Hypercomputer/tpu-recipes/tree/main/inference/trillium/vLLM/Qwen3)
- [vLLM Documentation](https://docs.vllm.ai/)
- [Qwen3-32B on HuggingFace](https://huggingface.co/Qwen/Qwen3-32B)
- [GCP TPU v6e Documentation](https://cloud.google.com/tpu/docs/v6e)
- [GCP A3 High VMs](https://cloud.google.com/compute/docs/accelerator-optimized-machines#a3-vms)

---

## 📝 License

This benchmarking study is provided as-is for reference purposes. Results may vary based on hardware availability, software versions, and workload characteristics.

*Benchmarks conducted: March 11, 2026*
