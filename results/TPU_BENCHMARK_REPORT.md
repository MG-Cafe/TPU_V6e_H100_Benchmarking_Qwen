# Qwen3-32B Inference Benchmarking Report — TPU v6e (Trillium)

## Executive Summary

This report presents the results of running the **Qwen3-32B** inference benchmark on **Google Cloud TPU v6e (Trillium)** using **vLLM** as the serving framework. The benchmark was configured with a **31,400-token input length** and **128-token output length** to evaluate long-context performance, enabling direct comparison with GPU-based benchmarks.

---

## Environment Details

| Parameter | Value |
|---|---|
| **GCP Project** | `<YOUR_GCP_PROJECT_ID>` |
| **TPU Type** | v6e-8 (Trillium) |
| **TPU Topology** | 2x4 (8 chips) |
| **Zone** | europe-west4-a |
| **Provisioning** | Spot VM |
| **TPU VM Name** | <YOUR_TPU_VM_NAME> |
| **Total HBM (High Bandwidth Memory)** | 249.97 GiB (8 × 31.25 GiB) |
| **HBM Used by Model** | 61.06 GiB |
| **HBM Available for KV Cache** | 183.91 GiB |

---

## Software Stack

| Component | Version / Details |
|---|---|
| **Serving Framework** | vLLM v0.13.0 |
| **Docker Image** | `vllm/vllm-tpu:latest` |
| **Runtime Version** | v2-alpha-tpuv6e |
| **Model** | [Qwen/Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) |
| **Model Architecture** | Qwen3ForCausalLM |
| **Model Precision** | bfloat16 |
| **KV Cache Precision** | fp8_e5m2 (automatic on v6e) |
| **KV Cache Dtype** | bfloat16 |

---

## Server Configuration

| Parameter | Value |
|---|---|
| **Tensor Parallel Size** | 8 |
| **Max Model Length** | 32,768 tokens |
| **Max Num Batched Tokens** | 2,048 |
| **Max Num Sequences** | 256 |
| **GPU Memory Utilization** | 0.98 |
| **Seed** | 42 |
| **Chunked Prefill** | Enabled |
| **KV Cache Capacity** | 753,280 tokens |
| **Max Concurrency at 32K** | 22.99x |
| **Number of KV Cache Blocks** | 11,770 per layer (64 layers) |

---

## Benchmark Configuration

| Parameter | Value |
|---|---|
| **Backend** | vllm |
| **Dataset** | random |
| **Number of Prompts** | 200 |
| **Input Length** | 31,400 tokens |
| **Output Length** | 128 tokens |
| **Request Rate** | ∞ (all requests sent at once) |
| **Seed** | 100 |
| **Benchmark Tool** | `vllm bench serve` |

---

## Benchmark Results

### Overall Performance

| Metric | Value |
|---|---|
| **Successful Requests** | 200 |
| **Failed Requests** | 0 |
| **Benchmark Duration** | 444.63 seconds (~7.4 min) |
| **Total Input Tokens** | 6,280,000 |
| **Total Generated Tokens** | 25,600 |
| **Request Throughput** | 0.45 req/s |
| **Output Token Throughput** | 57.58 tok/s |
| **Peak Output Token Throughput** | 269.00 tok/s |
| **Total Token Throughput** | 14,181.79 tok/s |
| **Peak Concurrent Requests** | 200 |

### Time to First Token (TTFT)

| Metric | Value |
|---|---|
| **Mean TTFT** | 221,157.94 ms (~3.7 min) |
| **Median TTFT** | 221,143.85 ms (~3.7 min) |
| **P99 TTFT** | 437,746.44 ms (~7.3 min) |

> **Note:** The high TTFT values are expected because all 200 requests (each with 31,400 input tokens) were sent simultaneously at infinite request rate. The server processes them in batches, so later requests queue behind earlier ones. The engine-level prompt throughput was ~15,698 tokens/s during processing.

### Time per Output Token (TPOT) — excluding 1st token

| Metric | Value |
|---|---|
| **Mean TPOT** | 140.08 ms |
| **Median TPOT** | 142.98 ms |
| **P99 TPOT** | 143.47 ms |

### Inter-token Latency (ITL)

| Metric | Value |
|---|---|
| **Mean ITL** | 140.08 ms |
| **Median ITL** | 138.96 ms |
| **P99 ITL** | 207.16 ms |

---

## Engine-Level Metrics (from server logs during benchmark)

| Metric | Value |
|---|---|
| **Avg Prompt Throughput** | ~15,698 tokens/s |
| **Avg Generation Throughput** | ~57.5 tokens/s |
| **Concurrent Running Requests** | ~10 |
| **GPU KV Cache Usage** | ~38.5% |
| **Prefix Cache Hit Rate** | ~4.8% |

---

## Pricing & Cost Analysis

### TPU v6e Pricing (On-Demand)

| Pricing Component | Value |
|---|---|
| **On-Demand Price per Chip** | $2.70/chip/hour |
| **Number of Chips** | 8 |
| **Total On-Demand Cost per Hour** | $21.60/hour |
| **Total On-Demand Cost per Minute** | $0.36/minute |

### Benchmark Cost Breakdown

| Metric | Value |
|---|---|
| **Benchmark Duration** | 444.63 seconds (7.41 minutes) |
| **Cost for This Benchmark Run** | ~$2.67 (on-demand pricing) |
| **Cost per 1M Input Tokens** | $0.43 |
| **Cost per 1M Output Tokens** | $104.30 |
| **Cost per 1M Total Tokens** | $0.42 |
| **Cost per Request** | $0.0133 |

### Price-Performance Metrics (for GPU comparison)

| Metric | Value |
|---|---|
| **Output Tokens per Dollar per Hour** | 2,666 tok/$ |
| **Total Tokens per Dollar per Hour** | 656,564 tok/$ |
| **Requests per Dollar per Hour** | 20.83 req/$ |
| **Cost Efficiency (output tok/s per $/hr)** | 2.67 tok/s per $/hr |
| **Cost Efficiency (total tok/s per $/hr)** | 656.56 tok/s per $/hr |

### Derivation Notes

- **Cost per 1M input tokens** = ($21.60/hr) / (14,124.21 input tok/s × 3600) × 1,000,000 = $0.43
- **Cost per 1M output tokens** = ($21.60/hr) / (57.58 output tok/s × 3600) × 1,000,000 = $104.30
- **Output tok/s per $/hr** = 57.58 tok/s / $21.60/hr = 2.67
- **Total tok/s per $/hr** = 14,181.79 tok/s / $21.60/hr = 656.56

> **Note:** Spot VM pricing is typically 60-91% cheaper than on-demand. This benchmark used a spot VM, but pricing calculations above use on-demand rates for fair comparison. Actual cost with spot pricing would be significantly lower.

---

## Key Observations

1. **Zero failures**: All 200 requests completed successfully with no errors.

2. **High prompt throughput**: The engine achieved ~15,698 tokens/s prompt throughput, demonstrating excellent prefill performance on the v6e-8 TPU for long-context inputs.

3. **Consistent decode latency**: TPOT and ITL values were very consistent:
   - Mean TPOT: 140.08 ms, P99 TPOT: 143.47 ms (only ~2.4% variance)
   - Mean ITL: 140.08 ms, P99 ITL: 207.16 ms

4. **Memory efficiency**: With 8 chips providing 250 GiB total HBM, the model used only 61 GiB (24.4%), leaving 184 GiB for KV cache. This allowed 753,280 tokens of KV cache capacity, supporting ~22.99x concurrency at 32K context length.

5. **FP8 KV cache**: The TPU v6e automatically uses fp8_e5m2 for KV cache, which doubles the effective KV cache capacity compared to bfloat16.

6. **Total token throughput**: At 14,181.79 tok/s total throughput (input + output), the system processed 6.3M tokens in ~7.4 minutes.

---

## Comparison-Ready Metrics (for GPU benchmarking comparison)

For direct comparison with GPU benchmarks, the key metrics to compare are:

### Performance Metrics

| Metric | TPU v6e-8 Value |
|---|---|
| **Output tok/s** | 57.58 |
| **Peak Output tok/s** | 269.00 |
| **Total tok/s (input+output)** | 14,181.79 |
| **Mean TTFT (ms)** | 221,157.94 |
| **Median TTFT (ms)** | 221,143.85 |
| **P99 TTFT (ms)** | 437,746.44 |
| **Mean TPOT (ms)** | 140.08 |
| **Median TPOT (ms)** | 142.98 |
| **P99 TPOT (ms)** | 143.47 |
| **Mean ITL (ms)** | 140.08 |
| **Median ITL (ms)** | 138.96 |
| **P99 ITL (ms)** | 207.16 |
| **Request throughput (req/s)** | 0.45 |
| **Prompt throughput (engine-level)** | ~15,698 tok/s |
| **Generation throughput (engine-level)** | ~57.5 tok/s |
| **Benchmark duration (s)** | 444.63 |
| **Successful/Failed requests** | 200 / 0 |

### Hardware Metrics

| Metric | TPU v6e-8 Value |
|---|---|
| **Accelerator type** | TPU v6e (Trillium) |
| **Number of accelerators** | 8 chips |
| **HBM per chip** | 31.25 GiB |
| **HBM total** | 249.97 GiB |
| **HBM used by model** | 61.06 GiB (24.4%) |
| **HBM for KV cache** | 183.91 GiB |
| **KV cache capacity** | 753,280 tokens |
| **Max concurrency at 32K ctx** | 22.99x |
| **KV cache utilization during benchmark** | ~38.5% |

### Pricing Metrics

| Metric | TPU v6e-8 Value |
|---|---|
| **On-demand price per chip/hr** | $2.70 |
| **Total on-demand cost per hour** | $21.60 |
| **Cost per 1M input tokens** | $0.43 |
| **Cost per 1M output tokens** | $104.30 |
| **Cost per request (31.4K in + 128 out)** | $0.0133 |
| **Output tok/s per $/hr** | 2.67 |
| **Total tok/s per $/hr** | 656.56 |

### Workload Configuration

| Parameter | Value |
|---|---|
| **Model** | Qwen/Qwen3-32B |
| **Model precision** | bfloat16 |
| **KV cache precision** | fp8_e5m2 |
| **Input length** | 31,400 tokens |
| **Output length** | 128 tokens |
| **Num prompts** | 200 |
| **Request rate** | ∞ (inf) |
| **Tensor parallelism** | 8 |
| **Max model len** | 32,768 |
| **Serving framework** | vLLM v0.13.0 |

---

## Infrastructure Details

- **Network**: test (VPC)
- **Subnet**: test (europe-west4, 10.164.0.0/20)
- **VM Type**: Spot (preemptible)
- **External IP**: <VM_EXTERNAL_IP>
- **Firewall Rules**: SSH access via IAP + external

---

## Reproduction Steps

1. Create TPU VM:
```bash
gcloud alpha compute tpus tpu-vm create <YOUR_TPU_VM_NAME> \
    --type v6e --topology 2x4 \
    --project <YOUR_GCP_PROJECT_ID> --zone europe-west4-a \
    --version v2-alpha-tpuv6e \
    --network test --subnetwork test --spot
```

2. Pull and run vLLM Docker:
```bash
sudo docker pull vllm/vllm-tpu:latest
sudo docker run -d --rm --name vllm-server --privileged --net=host \
    -v /dev/shm:/dev/shm --shm-size 200gb \
    -e HF_HOME=/dev/shm -e HF_TOKEN=<token> \
    vllm/vllm-tpu:latest \
    vllm serve Qwen/Qwen3-32B \
        --seed 42 --disable-log-requests \
        --gpu-memory-utilization 0.98 \
        --max-num-batched-tokens 2048 \
        --max-num-seqs 256 \
        --tensor-parallel-size 8 \
        --max-model-len 32768
```

3. Run benchmark:
```bash
sudo docker exec vllm-server bash -c '
    cd /workspace/vllm && \
    vllm bench serve \
        --backend vllm \
        --model "Qwen/Qwen3-32B" \
        --dataset-name random \
        --num-prompts 200 \
        --random-input-len=31400 \
        --random-output-len=128 \
        --seed 100
'
```

---

## Cleanup

To delete the TPU VM and avoid ongoing charges:
```bash
gcloud alpha compute tpus tpu-vm delete <YOUR_TPU_VM_NAME> \
    --project <YOUR_GCP_PROJECT_ID> --zone europe-west4-a --quiet
```

---

*Report generated: March 11, 2026*
*Recipe reference: https://github.com/AI-Hypercomputer/tpu-recipes/tree/main/inference/trillium/vLLM/Qwen3*
