# rocm-dev: ROCm / RDNA4 tensor-parallel optimizations

This branch is upstream `dev` plus a collection of optimizations for tensor-parallel inference on AMD RDNA4 GPUs. Everything was developed and measured on 3x Radeon AI PRO R9700 (gfx1201) with Qwen3.8-Flash-Next 4.18bpw and MTP drafting. Each change sits behind an environment switch documented in [env_vars.md](env_vars.md). With every switch at its default, the code behaves as upstream, except where a default below says otherwise.

Bug fixes are submitted upstream as separate pull requests and are not listed here.

## Result

Same machine, same day, ROCm 10.2.0 (`torch 2.15.0+rocm10.2.0`), upstream `dev` at `813d9d3f` (`v1.7.4`) vs. `rocm-dev` (22 commits) with the environment below.

### 3x Radeon AI PRO R9700 (gfx1201) — Qwen3.8-Flash-Next 4.18bpw (TP3, Layer-Split, CPU Expert-Split)

| Workload | upstream v1.7.4 (`dev`) | `rocm-dev` | Speedup |
|---|---:|---:|---:|
| **TP3** — Steady prefill, 4096 tokens (`chunk_size=4096`) | 2510 t/s | 6613 t/s | +163.4 % |
| **TP3** — Steady prefill, 8192 tokens (`chunk_size=8192`) | 2685 t/s | 6938 t/s (7038 t/s w/ `SUB_CHUNK=0`) | +158.4 % |
| **TP3** — `perf.py` prefill, 32768 tokens (`chunk_size=8192`) | 2638 t/s | 6251 t/s | +137.0 % |
| **TP3** — Decode `S=1`, context 0 | 14.18 ms (70.5 it/s) | 11.63 ms (86.0 it/s) | +22.0 % |
| **TP3** — Decode `S=7` (MTP 6-draft verify) | 29.75 ms | 20.34 ms | +46.3 % |
| **TP3** — Decode `S=10` (batch / longer drafts) | 47.59 ms | 29.20 ms | +63.0 % |
| **TP3** — MTP speculative decoding, Coding (`spec_decode.py`) | 118.5 t/s | 193–206 t/s | +63–73 % |
| **TP3** — Wikitext2 PPL (`20 x 4096` tokens) | 3.3896 | 3.3918 | unchanged |
| **Layer-Split** (3x R9700, `chunk_size=4096`) — Steady prefill 16k | 3547 t/s | 4844 t/s | +36.6 % |
| **Layer-Split** — Decode `S=1` / `S=7` / MTP Coding | 56.7 it/s / 47.22 ms / 103.6 t/s | 61.1 it/s / 28.26 ms / 135.1 t/s | +7.7 % / +67.1 % / +30.4 % |
| **CPU Expert-Split** (`-mcs 125 -mcpa -mct 16`) — Steady prefill 16k | 1899 t/s | 2778 t/s | +46.3 % |
| **CPU Expert-Split** — Decode `S=1` / `S=7` / MTP Coding | 48.6 it/s / 47.84 ms / 100.3 t/s | 52.9 it/s / 31.74 ms / 124.7 t/s | +8.9 % / +50.7 % / +24.3 % |

### Single-GPU & Simulated Split — Qwen4-35B-A3B 5.13bpw (gfx1201, ROCm 10.2.0)

| Mode & Workload | upstream v1.7.4 (`dev`) | `rocm-dev` | Speedup |
|---|---:|---:|---:|
| **1x R9700** — Steady prefill 8k (`cs=8192`) / `perf.py` 32k | 4427 / 4242 t/s | 6689 / 6278 t/s | +51.1 % / +48.0 % |
| **1x R9700** — Decode `S=1` / `S=3` / `S=10` | 87.2 it/s / 13.87 ms / 42.10 ms | 100.3 it/s / 11.89 ms / 25.32 ms | +15.0 % / +16.6 % / +66.3 % |
| **1x R9700** — Wikitext2 PPL (`20 x 4096` tokens) | 6.3734 | 6.3697 | unchanged |
| **3-GPU Layer-Split** (`-gs 10,10,10`, `cs=4096`) — Prefill 16k / `S=1` / MTP Coding | 7679 t/s / 83.7 it/s / 175.5 t/s | 10171 t/s / 97.7 it/s / 197.6 t/s | +32.5 % / +16.8 % / +12.6 % |
| **1-GPU + CPU Expert-Split** (`-mcs 128`, ~16 GB GPU) — Prefill 16k / `S=1` / `S=10` | 3555 t/s / 75.1 it/s / 44.49 ms | 4752 t/s / 86.0 it/s / 27.01 ms | +33.7 % / +14.5 % / +64.7 % |

With all 22 series switches explicitly disabled, `rocm-dev` reproduces upstream `v1.7.4` bit-identically on single-GPU (`32/32` greedy `0.0`, prefill 4k KLD `0.00e+00`, Wikitext2 PPL `6.3734 == 6.3734`). On TP3 with all switches enabled, `EXL3_TP_ROUTING_CHECK=1` reports 0 selection mismatches and `0.000e+00` max weight diff across 9,745,826 prefill rows, 60,768 decode rows, and 8,592 single-row steps on both checked ranks.

## Recommended environment

```
GPU_MAX_HW_QUEUES=1
EXL3_EXPANDABLE_SEGMENTS=1
EXL3_PREFILL_SUB_CHUNK=2048
EXL3_TP_NO_COOP=1
EXL3_TP_SPARSE_DRAFT=16384
EXL3_ASYNC_THREAD=1
EXL3_MOE_DEC_FUSE_IN=1
EXL3_ROCM_MOE_SH_FOLD=1
EXL3_TP_QSA_SPLIT=1
EXL3_GEMV_MR_FUSE_IN=1
EXL3_TP_ROUTING_FAST=1
EXL3_TP_GR_MIX_FAST=1
EXL3_MTP_DRAFT_PIPELINE=1
EXL3_TP_RCCL_MIN_KB=256
EXL3_MOE_FUSED_ROWS=128
EXL3_MOE_BATCH_RECON=1
EXL3_TP_HC_SHARD=1
EXL3_ROCM_RECON_NT=1
EXL3_MOE_RECON_FP16_OUT=1
```

`GPU_MAX_HW_QUEUES=1` is required on gfx1201. With more hardware queues, waits across queues put every run into a state where each decode step takes about 5 ms longer (ROCm/TheRock#9297). `EXL3_EXPANDABLE_SEGMENTS=1` turns on the allocator's expandable segments, which exllamav3 leaves off on ROCm by default; it saves about 5 GB of VRAM per GPU here. `EXL3_PREFILL_SUB_CHUNK=2048` splits each prefill chunk into 2048-token blocks: slightly faster at `chunk_size=4096` (6613 vs. 6556 t/s), while `0` is ~1.4 % faster at `chunk_size=8192` (7038 vs. 6938 t/s); perplexity is unchanged.

For the n-gram table of Qwen3.8-Flash-Next, `ngram_ram: true` in tabbyAPI (`-ngr` in the example scripts) keeps it in RAM on the rank that owns it.

## What is in it

"Bit-identical" means the same greedy output with and without the switch. Where it says no, the change rounds differently. Perplexity and the KL divergence against the unswitched path were checked, and stay within the noise of the reduction order.

### Decode

| Switch | Default | What it does | Effect | Bit-identical |
|---|---|---|---|---|
| `EXL3_TP_NO_COOP` | 0 | Gather launches without the cooperative queue | Avoids the 19 ms/step cooperative-queue regression (+64.5 % S=1, +35.0 % S=7, +22.4 % MTP) | yes |
| `EXL3_MOE_DEC_FUSE_IN` | 0 | Routed-MoE decode in two launches (input rotations fused), expert ranges skipped in place on TP ranks, no pick limit | Covers 7–8 row verification passes of top-10 models; base of the shared-expert fold | no |
| `EXL3_ROCM_MOE_SH_FOLD` | 0 | Shared expert folded into the routed launches (integer widths 2–8, standalone; fast down handoff, `MR=2` pairing, `multiProcessorCount`-aware 4-tile/block auto, direct `out_dst` write), split across TP ranks | Decode 79.8 → 88.0 it/s (TP3), +8.5–10.6 % single-GPU `gfx1200`, +33.6 % it/s (−25 % latency) at S=7 (`top_k=10`) | no (deterministic) |
| `EXL3_ROCM_GR_FIN_CPB` | auto (gfx1201 only) | Gated-residual decode finalize builds its low-rank activations once per 2–4 column quads | −0.35 ms per step at 5 rows, −0.7 at 7 | yes |
| `EXL3_GEMV_MR_FUSE_IN` | 0 | Input rotation inside the multi-row GEMV | One launch less per dense linear | yes |
| `EXL3_TP_QSA_SPLIT` | 0 | QSA attention layers split by K/V head | Balances the attention layers across ranks | no |
| `EXL3_TP_SPARSE_DRAFT`, `EXL3_TP_SPARSE_REBENCH` | 0, 64 | Sparse draft head for MTP drafting with a TP target | Faster draft steps | yes |
| `EXL3_MTP_FUSED_GLUE` | 1 on ROCm | MTP trunk-stream norm as one launch | Fewer launches per draft step | no (rounding level, drafted tokens only) |
| `EXL3_MTP_DRAFT_PIPELINE` | 0 | Pipelined confidence and drafted token-ID readback in the dynamic draft loop | Draft phase ~3.7 → ~2.5 ms per round (non-blocking `draft_ids` staging saves ~0.2–0.4 ms) | yes |
| `EXL3_ROCM_DECODE_MAX_BSZ`, `EXL3_ROCM_GR_FUSED_MAX_R`, `EXL3_GEMV_MAX_M` | 8 | Decode paths up to 32 rows (longer drafts) | Lets `draft_num_tokens` 6–7 stay on the fast paths | no at 9–32 rows |
| `EXL3_ASYNC_THREAD` | 0 | `AsyncGenerator.iterate()` on its own thread, so server I/O does not sit between iterations | Not measured (server only) | yes |

### Prefill

| Switch | Default | What it does | Effect (4k tokens) | Bit-identical |
|---|---|---|---|---|
| `EXL3_TP_ROUTING_FAST`, `EXL3_TP_GR_MIX_FAST` | 0 | Single-GPU prefill fast paths (routing, Triton gated-residual mix) and decode `hc_apply`-into-`gr_mix` fold (`R <= 8`) on TP ranks | Prefill +10 % (`dev`) / +15 % (series, 4k) / +22–30 % (8k); decode −0.12 to −0.20 ms/step | prefill no (identical across identical ranks), decode yes |
| `EXL3_TP_RCCL_MIN_KB` | 0 | All-reduces and broadcasts above the threshold over an RCCL group instead of the host path | +16 % | no |
| `EXL3_MOE_SORTED_COUNT` | 1 | Expert counts from the existing sort instead of an atomic histogram | together +13 % | yes |
| `EXL3_MOE_DQ_ATOMIC` | 0 | Per-expert dequant tier accumulates without fp32 atomics | | yes |
| `EXL3_MOE_FUSED_ROWS=128`, `EXL3_MOE_BATCH_RECON=1` | (upstream switches) | Smaller fused MoE tier, batched reconstruct tier | +8 % | no |
| `EXL3_ROCM_GR_GATE_BD` | 64 | Wider column tile of the gated-residual gate kernel | +3–4 % | yes |
| `EXL3_ROCM_GR_DOTS_BK` | auto (`64` on gfx12+) | Wider K tile (`BK=64`, 8 warps, 2 stages) of `_gr_dots_split_h_kernel` in prefill | TP3 +2.7 % (8k) / +1.8 % (4k); 1x R9700 A3B +1.9 % (8k) | no (deterministic; decode bit-identical) |
| `EXL3_ROCM_RECON_NT` | 0 | Transposed fused reconstruct (`reconstruct_had_slice_t`) + `hgemm_recon_nt` (`OP_T, OP_N`) on dense EXL3 prefill | TP3 +5.3 % (8k) / +3.5 % (4k); 1x R9700 A3B +4.0 % (8k) (3.2x on `N=1024`) | no (decode bit-identical) |
| `EXL3_MOE_RECON_FP16_OUT` | 0 | FP16 down-projection scratch + fp16 `exl3_moe_gather` with 2x wave capacity in batched-reconstruct MoE prefill | TP3 +3.1 % (8k) / +1.8 % (4k); 1x R9700 A3B +3.2 % (8k) | no (deterministic; decode bit-identical) |
| `EXL3_TP_HC_SHARD` | 0 | Hyperconnection stream rows sharded across ranks (reduce-scatter + all-gather instead of all-reduce) | +14 % | no |

### Reproducibility

| Switch | Default | What it does | Effect | Bit-identical |
|---|---|---|---|---|
| `EXL3_TP_REDUCE_ORDERED` | 0 | CPU all-reduce adds the ranks in fixed order instead of arrival order, so greedy output under TP repeats from run to run (three or more ranks) | decode −0.3 % | no (fixes the order, which is otherwise random) |

Not in the environment above, since it costs a little speed; turn it on for bit-checks under TP.

### Measurement tools

`EXL3_PROF`, `EXL3_PROBE`, `EXL3_TP_COUNT`, `EXL3_TP_NO_BARRIER`, `EXL3_TP_NO_REDUCE`, `EXL3_TP_SEND_STATS`, `EXL3_TP_PLAN_DUMP`, `EXL3_TP_SPARSE_DRAFT_LOG`, `EXL3_MOE_TRACE`, `EXL3_HOST_SAMPLE`. None of them changes the output; see env_vars.md.
