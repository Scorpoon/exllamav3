"""
GPU numerical parity tests for EXL3_TP_MLA_SPLIT=1 across MLA variants:
- Standard MLA (prefill MHA & absorbed, decode S=1 & S=4, FP16 & quantized cache)
- Gated MLA with learned sinks (Hy4/Hy4.1 geometry, including out_gate + sinks)
- Window-ring SWA MLA (Hy4/Hy4.1 sliding layers, prefill + decode)

Runs on any single GPU (AMD ROCm or NVIDIA CUDA) by splitting one MLAttention module into
2 and 4 TP head shards in-process and summing their outputs through a local all-reduce stub,
verifying numerical agreement against the unsplit reference module.
"""

import pytest
import torch

from exllamav3.cache import CacheLayer_MLA_fp16, CacheLayer_MLA_quant, MLARingLayerState, MLARingState
from exllamav3.modules import Linear, MLAttention, RMSNorm
from exllamav3.modules.quant import LinearFP16
from exllamav3.util.rope import RopeSettings, RopeStyle
from testlib.tp import FakeConsumer, FakeProducer, ctx


class _LocalSumBackend:
    """In-process all-reduce collector used to sum local head shards on a single GPU."""
    def __init__(self):
        self.partials = []

    def all_reduce(self, tensor: torch.Tensor, contrib: bool = True):
        if contrib:
            self.partials.append(tensor.clone())


def _make_fp16_linear(key: str, in_f: int, out_f: int, device: torch.device, out_dtype = torch.half) -> Linear:
    w = (torch.randn((out_f, in_f), dtype = torch.half, device = device) * (in_f ** -0.5)).contiguous()
    lin = Linear(
        config = None,
        key = key,
        in_features = in_f,
        out_features = out_f,
        qmap = None,
        out_dtype = out_dtype,
        pad_to = 1,
    )
    lin.device = device
    lin.inner = LinearFP16(
        in_f, out_f, w.t().contiguous(), None,
        full_in_features = in_f, full_out_features = out_f,
        out_dtype = out_dtype,
    )
    lin.quant_type = "fp16"
    return lin


def _make_rmsnorm(key: str, dim: int, device: torch.device, eps: float = 1e-5) -> RMSNorm:
    n = RMSNorm(config = None, key = key, rms_norm_eps = eps, out_dtype = torch.half)
    n.device = device
    n.weight = torch.ones((dim,), dtype = torch.half, device = device)
    return n


def _build_mla_module(
    device: torch.device,
    *,
    heads: int = 8,
    hidden: int = 256,
    q_lora: int = 128,
    kv_lora: int = 128,
    nope: int = 64,
    pe: int = 64,
    v_dim: int = 64,
    with_out_gate: bool = False,
    with_head_gate: bool = False,
    with_sinks: bool = False,
    window: int = 0,
    window_ring: bool = False,
    seed: int = 42,
) -> MLAttention:
    torch.manual_seed(seed)
    qk = nope + pe
    key = "model.layers.0.self_attn"
    subs = {
        "q_a_proj": _make_fp16_linear(f"{key}.q_a_proj", hidden, q_lora, device),
        "q_a_layernorm": _make_rmsnorm(f"{key}.q_a_layernorm", q_lora, device),
        "q_b_proj": _make_fp16_linear(f"{key}.q_b_proj", q_lora, heads * qk, device),
        "kv_a_proj_with_mqa": _make_fp16_linear(f"{key}.kv_a_proj_with_mqa", hidden, kv_lora + pe, device),
        "kv_a_layernorm": _make_rmsnorm(f"{key}.kv_a_layernorm", kv_lora, device),
        "o_proj": _make_fp16_linear(f"{key}.o_proj", heads * v_dim, hidden, device, out_dtype = torch.float),
    }
    if with_out_gate:
        subs["out_gate"] = _make_fp16_linear(f"{key}.linear_gate", hidden, heads * v_dim, device)
    if with_head_gate:
        subs["head_gate"] = _make_fp16_linear(f"{key}.head_gate", hidden, heads, device, out_dtype = torch.float)

    rope = RopeSettings(head_dim = pe, rope_theta = 10000.0, rope_style = RopeStyle.GPTJ)
    m = MLAttention(
        config = None,
        key = key,
        layer_idx = 0,
        hidden_size = hidden,
        num_q_heads = heads,
        kv_lora_rank = kv_lora,
        qk_nope_head_dim = nope,
        qk_rope_head_dim = pe,
        v_head_dim = v_dim,
        rope_settings = rope,
        q_lora_rank = q_lora,
        rms_norm_eps = 1e-5,
        out_dtype = torch.float,
        key_out_gate = "linear_gate" if with_out_gate else None,
        key_head_gate = "head_gate" if with_head_gate else None,
        key_sinks = "learnable_sink_param" if with_sinks else None,
        window = window,
        window_ring = window_ring,
        submodules = subs,
    )
    m.device = device
    m.w_uk_flat = (torch.randn((kv_lora, heads * nope), dtype = torch.half, device = device) * (kv_lora ** -0.5)).contiguous()
    m.w_uv_flat = (torch.randn((kv_lora, heads * v_dim), dtype = torch.half, device = device) * (kv_lora ** -0.5)).contiguous()
    if with_sinks:
        m.sinks = torch.randn((heads,), dtype = torch.float, device = device) * 0.25
    m.load_local(device)
    return m


def _split_mla_shards(ref: MLAttention, num_ranks: int, device: torch.device):
    # Move source to CPU for tp_export (matches _load_tp staging) or export directly
    exported = ref.tp_export(plan = {}, producer = FakeProducer())
    H = ref.num_q_heads
    step = H // num_ranks
    full_plan = {r: {ref.key: (r * step, (r + 1) * step, "heads")} for r in range(num_ranks)}
    shards = []
    for r in range(num_ranks):
        lctx = ctx(consumer = FakeConsumer(), device = device)
        lctx["plan"] = full_plan
        lctx["active_devices"] = list(range(num_ranks))
        lctx["device"] = r
        # Wrap consumer.recv to place tensors on the real GPU device
        orig_recv = lctx["consumer"].recv
        def _gpu_recv(obj, cuda = True, _orig = orig_recv, **kw):
            t = _orig(obj, cuda = False, **kw)
            if t is None:
                return None
            return t.to(device) if cuda else t
        lctx["consumer"].recv = _gpu_recv
        # Temporarily set device in lctx to real torch.device for module allocation
        lctx_gpu = dict(lctx)
        lctx_gpu["device"] = device
        # tp_single_owner reads local_context["plan"][d] over active_devices
        shard = MLAttention.tp_import(lctx_gpu, exported, full_plan[r])
        shards.append(shard)
    return shards


@pytest.mark.parametrize("num_ranks", [2, 4])
@pytest.mark.parametrize("cache_kind", ["fp16", "quant"])
@pytest.mark.parametrize("gated_sinks", [False, True])
@torch.inference_mode()
def test_tp_mla_split_paged_parity(monkeypatch, num_ranks, cache_kind, gated_sinks):
    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm GPU required")
    monkeypatch.setenv("EXL3_TP_MLA_SPLIT", "1")
    dev = torch.device("cuda:0")

    ref = _build_mla_module(
        dev,
        heads = 8,
        with_out_gate = gated_sinks,
        with_sinks = gated_sinks,
        window = 512 if gated_sinks else 0,
        seed = 100 + num_ranks + (10 if gated_sinks else 0),
    )

    def _make_cache_layer(mod):
        if cache_kind == "fp16":
            cl = CacheLayer_MLA_fp16(None, mod, max_num_tokens = 1024, cache_id = 1)
        else:
            cl = CacheLayer_MLA_quant(None, mod, max_num_tokens = 1024, cache_id = 1, k_bits = 4)
        cl.alloc(dev)
        return cl

    ref_cl = _make_cache_layer(ref)
    shards = _split_mla_shards(ref, num_ranks, dev)
    shard_cls = []
    for sh in shards:
        cl = _make_cache_layer(sh)
        sh.cache_layers = [cl]
        sh.tp_cache_lookup = {1: [cl]}
        sh.has_split_cache = True
        shard_cls.append(cl)

    bt = torch.arange(4, dtype = torch.int32, device = dev).unsqueeze(0)

    # 1. Prefill (seqlen = 160)
    torch.manual_seed(7)
    x_pf = torch.randn((1, 160, ref.hidden_size), dtype = torch.half, device = dev)
    cs0 = torch.tensor([0], dtype = torch.int32, device = dev)
    y_ref_pf = ref.forward(x_pf, {
        "attn_mode": "flash_attn", "cache": ref_cl, "block_table": bt, "cache_seqlens": cs0,
    })
    backend = _LocalSumBackend()
    for sh in shards:
        sh.forward(x_pf, {
            "attn_mode": "flash_attn", "cache": 1, "block_table": bt, "cache_seqlens": cs0, "backend": backend,
        })
    y_tp_pf = sum(backend.partials)
    max_diff_pf = (y_ref_pf - y_tp_pf).abs().max().item()
    assert max_diff_pf < 2e-2, f"Prefill mismatch ({cache_kind}, gated={gated_sinks}, R={num_ranks}): {max_diff_pf}"

    # 2. Decode S=1 and S=4
    pos = 160
    for qlen in (1, 4):
        x_dec = torch.randn((1, qlen, ref.hidden_size), dtype = torch.half, device = dev)
        cs = torch.tensor([pos], dtype = torch.int32, device = dev)
        y_ref = ref.forward(x_dec, {
            "attn_mode": "flash_attn", "cache": ref_cl, "block_table": bt, "cache_seqlens": cs,
        })
        backend = _LocalSumBackend()
        for sh in shards:
            sh.forward(x_dec, {
                "attn_mode": "flash_attn", "cache": 1, "block_table": bt, "cache_seqlens": cs, "backend": backend,
            })
        y_tp = sum(backend.partials)
        max_diff = (y_ref - y_tp).abs().max().item()
        assert max_diff < 2e-2, f"Decode S={qlen} mismatch ({cache_kind}, gated={gated_sinks}, R={num_ranks}): {max_diff}"
        pos += qlen


@torch.inference_mode()
def test_tp_mla_split_window_ring_parity(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm GPU required")
    monkeypatch.setenv("EXL3_TP_MLA_SPLIT", "1")
    dev = torch.device("cuda:0")

    ref = _build_mla_module(
        dev,
        heads = 8,
        with_out_gate = True,
        with_sinks = True,
        window = 512,
        window_ring = True,
        seed = 202,
    )
    shards = _split_mla_shards(ref, 4, dev)

    def _make_ring(mod):
        rl = MLARingLayerState(mod, max_batch_size = 2, max_history = 16, cache_id = 7,
                               layer_type = CacheLayer_MLA_fp16, layer_kwargs = {})
        rl.alloc(dev)
        return rl

    class _FakeCache:
        def __init__(self, rl):
            self._rl = rl
            self.model = type("M", (), {"loaded_tp": False})()
        def get_recurrent_layer(self, key):
            return self._rl
        def get_all_recurrent_layers(self):
            return {(0, 0): self._rl}

    ref_rl = _make_ring(ref)
    ref_cache = _FakeCache(ref_rl)
    ref_state = MLARingState(ref_cache, slot = 0, position = 0)
    sh_states = []
    for sh in shards:
        rl = _make_ring(sh)
        fc = _FakeCache(rl)
        sh.recurrent_layers = [rl]
        sh.tp_recurrent_lookup = {id(fc): [rl]}
        sh.has_split_cache = True
        sh_states.append((sh, MLARingState(fc, slot = 0, position = 0)))

    bt = torch.zeros((1, 4), dtype = torch.int32, device = dev)
    pos = 0
    for qlen in (128, 1, 8):
        x = torch.randn((1, qlen, ref.hidden_size), dtype = torch.half, device = dev)
        cs = torch.tensor([pos], dtype = torch.int32, device = dev)
        y_ref = ref.forward(x, {
            "attn_mode": "flash_attn", "cache": ref_cache, "block_table": bt,
            "cache_seqlens": cs, "recurrent_states": [ref_state],
        })
        ref_state.position += qlen
        ref_state.post_advance()

        backend = _LocalSumBackend()
        for sh, st in sh_states:
            sh.forward(x, {
                "attn_mode": "flash_attn", "cache": id(st.cache), "block_table": bt,
                "cache_seqlens": cs, "recurrent_states": [st.tp_export()], "backend": backend,
            })
            st.position += qlen
            st.post_advance()

        y_tp = sum(backend.partials)
        max_diff = (y_ref - y_tp).abs().max().item()
        assert max_diff < 2e-2, f"Ring parity mismatch at qlen={qlen}: {max_diff}"
        pos += qlen
