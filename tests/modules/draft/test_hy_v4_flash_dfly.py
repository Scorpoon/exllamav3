"""
HyV4Flash DFly2 / DFly2-LC drafter unit tests (CPU-only, no checkpoint required):
- HyV4DFlyInputLayer fuse012 gating (gate, gate1, gate2), sample_from_anchor row sizing, and tensor export
- HyV4DFlyLogitCorrectionHead low-rank SwiGLU + slot_scale math and tensor export
- HyV4FlashDFlyModel.sample_from_state in DFly2-LC mode (batched base_logits, slot_scale clamping,
  vocab_limit / suppress_token_id, and confidence_head_with_lc concatenation)
"""

from types import SimpleNamespace
import weakref

import pytest
import torch
import torch.nn.functional as F

from exllamav3.architecture.hy_v4_flash_dfly import (
    HyV4DFlyInputLayer,
    HyV4DFlyLogitCorrectionHead,
    HyV4FlashDFlyModel,
)


class _DummyNorm:
    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def forward(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        return x * self.scale


class _DummyLinear:
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None):
        # weight: (out, in)
        self.weight = weight
        self.bias = bias
        self.device = weight.device

    def prepare_for_device(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        return x.to(self.device)

    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        # Match LinearEXL3 / LinearFP16, which require contiguous inputs
        assert x.is_contiguous(), f"non-contiguous input {tuple(x.shape)}"
        y = F.linear(x.float(), self.weight.float(), self.bias.float() if self.bias is not None else None)
        return y.to(out_dtype) if out_dtype is not None else y


class _DummyEmbed:
    def __init__(self, table: torch.Tensor):
        self.table = table
        self.device = table.device

    def forward(self, ids: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        y = self.table[ids]
        return y.to(out_dtype) if out_dtype is not None else y


@pytest.mark.nogpu
def test_dfly_input_layer_fuse012_and_sample_from_anchor():
    h = 8
    layer = object.__new__(HyV4DFlyInputLayer)
    layer.key = "model.dfly_layers.mtp_fusion"
    layer.device = torch.device("cpu")
    layer.hidden_size = h
    layer.mask_token_id = 3
    layer.block_size = 5
    layer.sample_from_anchor = True
    layer.fuse012 = True
    layer.max_rows = 5
    layer.enorm = _DummyNorm(1.0)
    layer.hnorm = _DummyNorm(1.0)
    eh_w = torch.randn(h, 2 * h)
    layer.eh_proj = _DummyLinear(eh_w)
    layer.gate = torch.full((h,), 0.5)
    layer.gate1 = torch.full((h,), 0.25)
    layer.gate2 = torch.full((h,), -0.125)
    layer.mask_emb = None

    table = torch.randn(8, h)
    te = _DummyEmbed(table)
    layer.target_embedding = weakref.ref(te)

    seed_ids = torch.tensor([[1], [2]])
    target_hidden = torch.randn(2, 1, h)
    params = {"target_hidden": target_hidden, "draft_block_window": 4}
    out = HyV4DFlyInputLayer.forward(layer, seed_ids, params)

    # sample_from_anchor=True -> rows == window (no +1)
    assert out.shape == (2, 4, h)
    seed_emb = table[seed_ids].half().float()
    mask_emb = table[torch.full((1, 1), 3)].half().float()
    fused = F.linear(torch.cat((seed_emb.half(), target_hidden.half()), dim = -1).float(), eh_w)

    assert torch.allclose(out[:, 0:1], seed_emb + 0.5 * fused, atol = 1e-4)
    assert torch.allclose(out[:, 1:2], mask_emb + 0.25 * fused, atol = 1e-4)
    assert torch.allclose(out[:, 2:3], mask_emb - 0.125 * fused, atol = 1e-4)
    assert torch.allclose(out[:, 3:4], mask_emb.expand(2, 1, h), atol = 1e-4)

    tensors = HyV4DFlyInputLayer.get_tensors(layer)
    assert set(tensors.keys()) == {
        "model.dfly_layers.mtp_fusion.gate",
        "model.dfly_layers.mtp_fusion.gate1",
        "model.dfly_layers.mtp_fusion.gate2",
    }

    # Hy4.0 mode (sample_from_anchor=False, fuse012=False) -> rows == window + 1
    layer.sample_from_anchor = False
    layer.fuse012 = False
    layer.gate1 = None
    layer.gate2 = None
    layer.max_rows = 32
    out_legacy = HyV4DFlyInputLayer.forward(layer, seed_ids, params)
    assert out_legacy.shape == (2, 5, h)
    assert torch.allclose(out_legacy[:, 1:2], mask_emb.expand(2, 1, h), atol = 1e-4)


@pytest.mark.nogpu
def test_dfly_logit_correction_head_math_and_slot_scale():
    torch.manual_seed(0)
    h, w, r, v = 8, 12, 4, 16
    head = object.__new__(HyV4DFlyLogitCorrectionHead)
    head.key = "model.dfly_layers.logit_correction"
    head.device = torch.device("cpu")
    head.rank = r
    head.num_slots = 3
    head.hidden_norm = _DummyNorm(1.0)
    head.embed_norm = _DummyNorm(1.0)
    w_gate = torch.randn(w, 2 * h)
    w_up = torch.randn(w, 2 * h)
    w_down = torch.randn(r, w)
    w_out = torch.randn(v, r)
    head.gate_proj = _DummyLinear(w_gate)
    head.up_proj = _DummyLinear(w_up)
    head.down_proj = _DummyLinear(w_down)
    head.out_proj = _DummyLinear(w_out)
    head.slot_scale = torch.tensor([0.5, 1.5, 2.0])

    logits = torch.randn(2, 1, v)
    hidden = torch.randn(2, 1, h).half()
    prev_emb = torch.randn(2, 1, h).half()

    corrected, low = HyV4DFlyLogitCorrectionHead.correct_logits(head, logits, hidden, prev_emb, 1, {})

    c = torch.cat((hidden, prev_emb), dim = -1).float()
    a = F.silu(F.linear(c, w_gate)) * F.linear(c, w_up)
    expected_low = F.linear(a.half().float(), w_down) * 1.5
    expected_delta = F.linear(expected_low.half().float(), w_out)
    assert torch.allclose(low.float(), expected_low.half().float(), atol = 1e-4)
    assert torch.allclose(corrected, logits + expected_delta, atol = 1e-4)
    assert set(HyV4DFlyLogitCorrectionHead.get_tensors(head).keys()) == {
        "model.dfly_layers.logit_correction.slot_scale"
    }


@pytest.mark.nogpu
def test_dfly_sample_from_state_logit_correction_and_conf_with_lc():
    torch.manual_seed(1)
    h, w, r, v = 8, 12, 4, 16
    unpadded_v = 14

    head = object.__new__(HyV4DFlyLogitCorrectionHead)
    head.key = "model.dfly_layers.logit_correction"
    head.device = torch.device("cpu")
    head.rank = r
    head.num_slots = 3
    head.hidden_norm = _DummyNorm(1.0)
    head.embed_norm = _DummyNorm(1.0)
    head.gate_proj = _DummyLinear(torch.randn(w, 2 * h) * 0.1)
    head.up_proj = _DummyLinear(torch.randn(w, 2 * h) * 0.1)
    head.down_proj = _DummyLinear(torch.randn(r, w) * 0.1)
    head.out_proj = _DummyLinear(torch.randn(v, r) * 0.1)
    head.slot_scale = torch.tensor([1.0, 1.0, 1.0])

    lm_head = _DummyLinear(torch.randn(v, h))
    te = _DummyEmbed(torch.randn(v, h))
    class _DummyTarget:
        def __init__(self):
            self.modules = [te, lm_head]
            self.logit_layer_idx = 1
            self.config = SimpleNamespace(vocab_size = v, unpadded_vocab_size = unpadded_v)

    target = _DummyTarget()

    conf_w = torch.randn(1, h + r)
    conf_b = torch.randn(1)
    conf_head = _DummyLinear(conf_w, conf_b)

    model = object.__new__(HyV4FlashDFlyModel)
    model.attached_model = weakref.ref(target)
    model.head = head
    model.input_layer = SimpleNamespace(target_embedding = weakref.ref(te))
    model.block_size = 7
    model.sample_from_anchor = True
    model.use_logit_correction = True
    model.confidence_head_with_lc = True
    model.confidence = conf_head

    # Requesting draft_window=5 must clamp to len(slot_scale)=3
    state = torch.randn(2, 5, h).half()
    params = {
        "dfly_seed_emb": torch.randn(2, 1, h).half(),
        "draft_window": 5,
        "export_draft_conf": True,
        "suppress_token_id": 0,
    }
    ids = HyV4FlashDFlyModel.sample_from_state(model, state, params)
    assert ids.shape == (2, 3)
    assert (ids < unpadded_v).all()
    assert (ids != 0).all()
    assert params["draft_conf"].shape == (2, 3)

    # Also cover confidence_head_with_lc=False when bsz > 1 and window < state.shape[1]
    model.confidence_head_with_lc = False
    model.confidence = _DummyLinear(torch.randn(1, h), torch.randn(1))
    head.slot_scale = torch.ones(7)
    state_b3 = torch.randn(3, 7, h).half()
    params_b3 = {
        "dfly_seed_emb": torch.randn(3, 1, h).half(),
        "draft_window": 4,
        "export_draft_conf": True,
    }
    ids_b3 = HyV4FlashDFlyModel.sample_from_state(model, state_b3, params_b3)
    assert ids_b3.shape == (3, 4)
    assert (ids_b3 < unpadded_v).all()
    assert params_b3["draft_conf"].shape == (3, 4)


@pytest.mark.nogpu
def test_dfly_sample_from_state_tp_matches_non_tp():
    torch.manual_seed(7)
    h, w, r, v = 8, 12, 4, 16
    unpadded_v = 13

    head = object.__new__(HyV4DFlyLogitCorrectionHead)
    head.key = "model.dfly_layers.logit_correction"
    head.device = torch.device("cpu")
    head.rank = r
    head.num_slots = 4
    head.hidden_norm = _DummyNorm(1.0)
    head.embed_norm = _DummyNorm(1.0)
    head.gate_proj = _DummyLinear(torch.randn(w, 2 * h) * 0.1)
    head.up_proj = _DummyLinear(torch.randn(w, 2 * h) * 0.1)
    head.down_proj = _DummyLinear(torch.randn(r, w) * 0.1)
    head.out_proj = _DummyLinear(torch.randn(v, r) * 0.1)
    head.slot_scale = torch.tensor([0.7, 1.0, 1.2, 0.9])

    lm_w = torch.randn(v, h)
    lm_head = _DummyLinear(lm_w)
    te = _DummyEmbed(torch.randn(v, h))
    conf_head = _DummyLinear(torch.randn(1, h + r), torch.randn(1))

    class _Target:
        def __init__(self, loaded_tp: bool):
            self.loaded_tp = loaded_tp
            self.modules = [te, lm_head]
            self.logit_layer_idx = 1
            self.config = SimpleNamespace(vocab_size = v, unpadded_vocab_size = unpadded_v)
            self.tp_calls = []

        def tp_dispatch_lm_head_logits(self, state: torch.Tensor, vocab_size: int | None = None):
            self.tp_calls.append((tuple(state.shape), vocab_size))
            out = lm_head.forward(state, {})
            return out[..., :vocab_size] if vocab_size is not None else out

    state = torch.randn(2, 4, h).half()
    seed_emb = torch.randn(2, 1, h).half()

    def _run(loaded_tp: bool):
        tgt = _Target(loaded_tp)
        m = object.__new__(HyV4FlashDFlyModel)
        m.attached_model = weakref.ref(tgt)
        m.head = head
        m.input_layer = SimpleNamespace(target_embedding = weakref.ref(te))
        m.block_size = 4
        m.sample_from_anchor = True
        m.use_logit_correction = True
        m.confidence_head_with_lc = True
        m.confidence = conf_head
        p = {
            "dfly_seed_emb": seed_emb.clone(),
            "draft_window": 4,
            "export_draft_conf": True,
            "suppress_token_id": 2,
        }
        ids = HyV4FlashDFlyModel.sample_from_state(m, state.clone(), p)
        return ids, p["draft_conf"], tgt

    ids_ls, conf_ls, _ = _run(False)
    ids_tp, conf_tp, tgt_tp = _run(True)
    assert tgt_tp.tp_calls == [((2, 4, h), unpadded_v)]
    assert torch.equal(ids_ls, ids_tp)
    assert torch.equal(conf_ls, conf_tp)


@pytest.mark.nogpu
def test_dfly_attach_to_tp_target_binds_output_shards():
    from exllamav3.modules import MLAttention, RMSNorm

    def _make_mla(layer_idx: int, num_q_heads: int):
        a = object.__new__(MLAttention)
        a.key = f"model.layers.{layer_idx}.self_attn"
        a.layer_idx = layer_idx
        a.num_q_heads = num_q_heads
        a.kv_lora_rank = 64
        a.qk_rope_head_dim = 16
        a.indexer_mode = "full"
        a.index_topk = 64
        a.cache_source_shard = None
        return a

    def _make_norm(key: str):
        n = object.__new__(RMSNorm)
        n.key = key
        return n

    class _Emb:
        pass
    emb_ls, emb_tp = _Emb(), _Emb()
    src_ls = _make_mla(2, 8)
    src_tp = _make_mla(2, 8)
    norm_ls, norm_tp = _make_norm("model.norm"), _make_norm("model.norm")
    blk_ls = SimpleNamespace(attn = src_ls)
    blk_tp = SimpleNamespace(attn = src_tp)

    class _Target:
        def __init__(self):
            self.loaded_tp = False
            self.modules = [emb_ls, blk_ls, norm_ls, object()]
            self.logit_layer_idx = 3

        def tp_output_rank_modules(self):
            return [emb_tp, blk_tp, norm_tp, object()]

    dfly_attn = _make_mla(0, 8)
    dfly = object.__new__(HyV4FlashDFlyModel)
    dfly.config = SimpleNamespace(dfly_kv_layers = [2], dfly_index_layers = [2])
    dfly.attn_modules = [dfly_attn]
    dfly.input_layer = SimpleNamespace(target_embedding = None)
    dfly.history_width = 64
    dfly.draft_verifier_params = {}

    target = _Target()
    # First attach before _load_tp: resolves target_source_keys against target.modules
    HyV4FlashDFlyModel.attach_to(dfly, target)
    assert dfly.input_layer.target_embedding() is emb_ls
    assert dfly_attn.cache_source_shard is None
    assert HyV4FlashDFlyModel.target_source_keys(dfly) == {"model.layers.2.self_attn"}
    assert dfly.draft_verifier_params["export_mla_selection"] == frozenset({2})
    assert dfly.draft_verifier_params["export_state_norm_keys"] == {"model.norm"}

    # Second attach after _load_tp: binds output-rank shards directly
    target.loaded_tp = True
    HyV4FlashDFlyModel.attach_to(dfly, target)
    assert dfly.input_layer.target_embedding() is emb_tp
    assert dfly_attn.cache_source_shard() is src_tp

    # Missing shard on output rank must fail loudly
    src_tp.num_q_heads = 0
    with pytest.raises(AssertionError, match = "not resident on the TP output device"):
        HyV4FlashDFlyModel.attach_to(dfly, target)


@pytest.mark.nogpu
def test_mp_model_forward_lm_head_logits_single_and_gather():
    from exllamav3.model.model_tp_fn import mp_model_forward_lm_head_logits

    torch.manual_seed(3)
    h, v_full, v_unpadded = 8, 16, 13
    w_full = torch.randn(v_full, h)
    x = torch.randn(2, 3, h)
    expected = F.linear(x, w_full)[..., :v_unpadded]

    # Single-rank fast path (no gather)
    ctx_single = {
        "inf_consumer": None,
        "device": 0,
        "output_device": 0,
        "backend": None,
        "logits_module": _DummyLinear(w_full),
    }
    out_single = mp_model_forward_lm_head_logits(ctx_single, x, {}, 0, None, None, v_unpadded)
    assert torch.allclose(out_single, expected, atol = 1e-5)

    # Multi-rank gather path across 2 shards + 1 empty rank (ldim=0)
    gathered_chunks = {}

    class _FakeGatherBackend:
        def broadcast(self, t, src):
            pass

        def gather(self, local, out, devices, out_dev, ldims):
            gathered_chunks[len(gathered_chunks)] = local.clone()
            if out is not None:
                pos = 0
                for d_idx, ldim in enumerate(ldims):
                    if ldim > 0:
                        out[..., pos : pos + ldim] = gathered_chunks[d_idx]
                        pos += ldim

    backend = _FakeGatherBackend()
    shards = [(0, _DummyLinear(w_full[:10])), (10, _DummyLinear(w_full[10:])), (-1, None)]
    ldims = [10, 6, 0]
    gather_devs = [0, 1, 2]
    results = []
    cpu = torch.device("cpu")
    for dev, (off, mod) in enumerate(shards):
        if mod is not None:
            mod.out_dtype = torch.float
        lctx = {
            "inf_consumer": None,
            "device": cpu,
            "output_device": cpu if dev == 2 else torch.device("meta"),
            "backend": backend,
            "logits_module": mod,
        }
        inp = x if dev == 2 else (tuple(x.shape), x.dtype)
        # Seed dummy x for non-output ranks in this CPU unit test
        if dev != 2:
            backend.broadcast = lambda t, src, _x=x: t.copy_(_x)
        else:
            backend.broadcast = lambda t, src: None
        results.append(mp_model_forward_lm_head_logits(lctx, inp, {}, off, gather_devs, ldims, v_unpadded))

    assert results[0] is None and results[1] is None
    assert results[2].shape == (2, 3, v_unpadded)
    assert torch.allclose(results[2], expected, atol = 1e-5)
