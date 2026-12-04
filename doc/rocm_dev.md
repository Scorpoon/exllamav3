# rocm-dev: ROCm / RDNA4 tensor-parallel optimizations

This branch is upstream `dev` plus a collection of optimizations for tensor-parallel inference on AMD RDNA4 GPUs. Everything was developed and measured on 3x Radeon AI PRO R9700 (gfx1201) with Qwen3.8-Flash-Next 4.18bpw and MTP drafting. Each change sits behind an environment switch documented in [env_vars.md](env_vars.md). With every switch at its default, the code behaves as upstream, except where a default below says otherwise.

Bug fixes are submitted upstream as separate pull requests and are not listed here.

## Result

Same machine, same day, ROCm 10.3, `eval/perf.py` and `eval/spec_decode.py` with the environment below:

| | upstream v1.7.0 | rocm-dev |
|---|---|---|
| decode, 1 token per forward (`perf.py`, context 0) | 42.2 it/s | 86.1 it/s |
| MTP speculative decoding, Coding prompt (`spec_decode.py`) | 103–109 t/s | 199–204 t/s |
| prefill, 4096 tokens | 2763 t/s | 5552 t/s |
| prefill, 16384 tokens | 2680 t/s | 5371 t/s |

## Recommended environment

```
GPU_MAX_HW_QUEUES=1
PYTORCH_ALLOC_CONF=expandable_segments:True
PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
EXL3_TP_NO_COOP=1
EXL3_TP_SPARSE_DRAFT=16384
EXL3_ASYNC_THREAD=1
EXL3_TP_REWIND_ASYNC=1
EXL3_MOE_DEC_FUSE_IN=1
EXL3_ROCM_MOE_SH_FOLD=1
EXL3_TP_QSA_SPLIT=1
EXL3_GEMV_MR_FUSE_IN=1
EXL3_TP_ROUTING_FAST=1
EXL3_TP_GR_MIX_FAST=1
EXL3_MTP_DRAFT_PIPELINE=1
EXL3_GDN_REWIND_DEFER=1
EXL3_TP_RCCL_MIN_KB=256
EXL3_MOE_FUSED_ROWS=128
EXL3_MOE_BATCH_RECON=1
EXL3_TP_HC_SHARD=1
```

`GPU_MAX_HW_QUEUES=1` is required on gfx1201. With more hardware queues, waits across queues put every run into a state where each decode step takes about 5 ms longer (ROCm/TheRock#9297). `expandable_segments` saves about 5 GB of VRAM per GPU; exllamav3 does not enable it on ROCm by itself.

For the n-gram table of Qwen3.8-Flash-Next, `ngram_ram: true` in tabbyAPI (`-ngr` in the example scripts) keeps it in RAM on the rank that owns it.

## What is in it

"Bit-identical" means the same greedy output with and without the switch. Where it says no, the change rounds differently. Perplexity and the KL divergence against the unswitched path were checked, and stay within the noise of the reduction order.

### Decode

| Switch | Default | What it does | Effect | Bit-identical |
|---|---|---|---|---|
| `EXL3_TP_NO_COOP` | 0 | Gather launches without the cooperative queue | Removes the intermittent slow state, 18.0 → 11.6 ms per step | yes |
| `EXL3_ROCM_MOE_EP`, `EXL3_ROCM_MOE_SH_FUSED` | 1 | RDNA MoE decode op under expert parallelism, shared expert in the same op | Largest part of the decode gain | yes |
| `EXL3_MOE_DEC_ROWS` | 1 on ROCm | Decode scratch for up to 6 rows (MTP verification) | Keeps verification passes on the decode op | yes |
| `EXL3_MOE_DEC_FUSE_IN` | 0 | Routed-MoE decode in two launches | Fewer launches per layer | yes |
| `EXL3_ROCM_MOE_SH_DEC`, `EXL3_ROCM_MOE_SH_FOLD` | 0 | Shared expert through the RDNA op, folded into the routed launches (any width 2–8 bits) | SH_FOLD: 2.18bpw decode +11.5 % | SH_DEC yes, SH_FOLD no (deterministic) |
| `EXL3_ROCM_MOE_FOLD_DN` | 1 | Shorter down launch of the folded op | −0.5 ms per step at 5 rows | yes |
| `EXL3_GEMV_MR_FUSE_IN` | 0 | Input rotation inside the multi-row GEMV | One launch less per dense linear | yes |
| `EXL3_TP_QSA_SPLIT` | 0 | QSA attention layers split by K/V head | Balances the attention layers across ranks | no |
| `EXL3_TP_SPARSE_DRAFT`, `EXL3_TP_SPARSE_REBENCH` | 0, 64 | Sparse draft head for MTP drafting with a TP target | Faster draft steps | yes |
| `EXL3_TP_REWIND_ASYNC` | 0 | GDN state rewind as a deferred TP command | Less host time per round | yes |
| `EXL3_MTP_FUSED_GLUE` | 1 on ROCm | Grouped MTP trunk norm as one launch | Fewer launches per draft step | yes |
| `EXL3_MTP_DRAFT_PIPELINE` | 0 | Pipelined confidence readback in the dynamic draft loop | Draft phase 3.70 → 3.37 ms per round | yes |
| `EXL3_GDN_REWIND_DEFER` | 0 | Target rewinds deferred to the next forward | −0.2 ms host time per round | yes |
| `EXL3_ROCM_GR_DECODE` | 0 | Decode residual update folded into the next gated-residual mix | +0.9 % decode without TP | yes |
| `EXL3_ROCM_DECODE_MAX_BSZ`, `EXL3_ROCM_GR_FUSED_MAX_R`, `EXL3_GEMV_MAX_M` | 8 | Decode paths up to 32 rows (longer drafts) | Lets `draft_num_tokens` 6–7 stay on the fast paths | no at 9–32 rows |
| `EXL3_ASYNC_THREAD` | 0 | `AsyncGenerator.iterate()` on its own thread, so server I/O does not sit between iterations | Not measured (server only) | yes |

### Prefill

| Switch | Default | What it does | Effect (4k tokens) | Bit-identical |
|---|---|---|---|---|
| `EXL3_TP_ROUTING_FAST`, `EXL3_TP_GR_MIX_FAST` | 0 | Single-GPU prefill fast paths (routing, gated-residual mix) on TP ranks | +9–13 % | yes |
| `EXL3_TP_RCCL_MIN_KB` | 0 | All-reduces and broadcasts above the threshold over an RCCL group instead of the host path | +16 % | no |
| `EXL3_MOE_SORTED_COUNT` | 1 | Expert counts from the existing sort instead of an atomic histogram | together +13 % | yes |
| `EXL3_MOE_DQ_ATOMIC` | 0 | Per-expert dequant tier accumulates without fp32 atomics | | yes |
| `EXL3_MOE_FUSED_ROWS=128`, `EXL3_MOE_BATCH_RECON=1` | (upstream switches) | Smaller fused MoE tier, batched reconstruct tier | +8 % | no |
| `EXL3_ROCM_GR_GATE_BD` | 64 | Wider column tile of the gated-residual gate kernel | +3–4 % | yes |
| `EXL3_TP_HC_SHARD` | 0 | Hyperconnection stream rows sharded across ranks (reduce-scatter + all-gather instead of all-reduce) | +14 % | no |

### Measurement tools

`EXL3_PROF`, `EXL3_PROBE`, `EXL3_TP_COUNT`, `EXL3_TP_NO_BARRIER`, `EXL3_TP_NO_REDUCE`, `EXL3_TP_SEND_STATS`, `EXL3_TP_PLAN_DUMP`, `EXL3_TP_SPARSE_DRAFT_LOG`, `EXL3_MOE_TRACE`, `EXL3_HOST_SAMPLE`, `EXL3_GEMV_MR_FUSE_IN_TRACE` / `_CHECK`. None of them changes the output; see env_vars.md.
