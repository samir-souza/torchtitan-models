"""GR00T N1.6 per-block battery: NVIDIA reference vs ours, and CPU vs Neuron eager vs Neuron compiled.

Every block is imported, never re-implemented: ours from ``torchtitan_models.models.gr00t_n1_6``, the
reference from Isaac-GR00T n1d6 (head blocks in-process, ``tests/reference.py``; Eagle backbone
blocks in the transformers-4.51 reference venv, ``tests/reference/block_reference.py``). Both carry the
pretrained ``nvidia/GR00T-N1.6-3B`` weights (plus the same seeded ``mask_token``) and receive the exact
inputs the block sees in a real forward pass over a LIBERO-10 batch that includes the task-5 prompt
("pick up the book ...") and state dropout on half of the samples:

1. ``capture``: our fp32 model on CPU records each block's ``(args, kwargs)`` with forward pre-hooks,
   twice: at the original lengths (``ref`` capture, reference layout) and at the training lengths
   (``train`` capture, ``align_seq_lengths``; plus bf16 dtypes of the bf16 model, as N1.7's battery).
2. ``reference``: every block with a reference counterpart runs forward + backward in fp32 on both
   sides with the same upstream gradient (zero on padded tokens, whose outputs the models never use).
   Inputs are only translated to the reference's calling convention (packed images + ``win_meta_list``
   for SigLIP2, additive 4-D masks and ``position_embeddings`` for Qwen3, 2-D bool masks for the DiT).
   Compared: output, input gradients, parameter gradients (relative L2, valid tokens).
3. ``device``: the N1.7 battery's configurations on the ``train`` capture: ``cpu-fp32`` (reference),
   ``cpu-bf16`` (bf16 noise floor), ``neuron-eager-{fp32,bf16}``, ``neuron-compiled-{fp32,bf16}``,
   including the training compile regions: the frozen backbone prefix (``forward_frozen``: SigLIP2 +
   projector + embedding + LLM layers 0-11, one graph), each trainable LLM layer, each DiT block.
   ``--configs cpu`` runs only the CPU configurations (Neuron cores busy).
4. ``report``: ``report.md`` / ``summary.json``.

    PYTHONPATH=<repo> python -m torchtitan_models.models.gr00t_n1_6.tests.block_battery all [--configs cpu|all] [--workers 8]

Verdicts (as N1.7): fp32 PASS <= 2e-3, WARN <= 2e-2; bf16 PASS <= 3x the CPU-bf16 error (floor 1e-3),
WARN <= 10x; non-finite or crash = FAIL. Reference column: PASS <= 1e-4, WARN <= 1e-3 (fp32 vs fp32).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from torchtitan_models._compat import ensure_torchtitan_importable  # noqa: E402

ensure_torchtitan_importable()

import torch  # noqa: E402
from torch.utils._pytree import tree_flatten, tree_map  # noqa: E402

from torchtitan_models.models.gr00t_n1_7.tests import block_battery as n17  # noqa: E402

VB = "backbone.vision_model"
LM = "backbone.language_model"
RV = "backbone.model.vision_model.vision_model"  # reference prefixes (Gr00tN1d6)
RL = "backbone.model.language_model.model"
# (name, our module path, description, reference kind: None | "head" | "eagle")
BLOCKS: list[tuple[str, str, str, str | None]] = [
    ("vit.embeddings", f"{VB}.embeddings", "SiglipEmbeddings (patch Linear + resized position table)", None),
    ("vit.layer0.attn", f"{VB}.encoder.layers.0.self_attn", "SiglipAttention (per image, 324 patches)", "eagle"),
    ("vit.layer0.mlp", f"{VB}.encoder.layers.0.mlp", "SiglipMLP", "eagle"),
    ("vit.layer0", f"{VB}.encoder.layers.0", "SiglipEncoderLayer (first)", "eagle"),
    ("vit.layer26", f"{VB}.encoder.layers.26", "SiglipEncoderLayer (last)", "eagle"),
    ("vit", VB, "Siglip2VisionModel (27 layers + post LN)", "eagle"),
    ("mlp1", "backbone.mlp1", "EagleProjector (pixel unshuffle + mlp1)", "eagle"),
    ("embed_tokens", f"{LM}.embed_tokens", "Qwen3 token embedding", "eagle"),
    ("llm.layer0.attn", f"{LM}.layers.0.self_attn", "TextAttention (GQA, q/k norm, RoPE, causal + pad)", "eagle"),
    ("llm.layer0.mlp", f"{LM}.layers.0.mlp", "TextMLP (SwiGLU)", "eagle"),
    ("llm.layer0", f"{LM}.layers.0", "TextDecoderLayer (first, frozen)", "eagle"),
    ("llm.layer11", f"{LM}.layers.11", "TextDecoderLayer (last frozen)", "eagle"),
    ("llm.layer12", f"{LM}.layers.12", "TextDecoderLayer (first trainable)", "eagle"),
    ("llm.layer15", f"{LM}.layers.15", "TextDecoderLayer (last)", "eagle"),
    ("llm.norm", f"{LM}.norm", "final RMSNorm", "eagle"),
    ("frozen_prefix", "@frozen_prefix", "backbone.forward_frozen: ViT + mlp1 + embed + LLM 0-11 (training graph)", None),
    ("backbone", "backbone", "EagleBackbone (features after final norm)", "eagle"),
    ("head.vlln", "action_head.vlln", "VL LayerNorm", "head"),
    ("head.state_encoder", "action_head.state_encoder", "CategorySpecificMLP (state)", "head"),
    ("head.action_encoder", "action_head.action_encoder", "MultiEmbodimentActionEncoder", "head"),
    ("head.timestep_encoder", "action_head.model.timestep_encoder", "TimestepEncoder", "head"),
    ("dit.block0.norm1", "action_head.model.transformer_blocks.0.norm1", "AdaLayerNorm", None),
    ("dit.block0.attn1", "action_head.model.transformer_blocks.0.attn1", "Attention (cross, text keys)", None),
    ("dit.block0.ff", "action_head.model.transformer_blocks.0.ff", "FeedForward (GELU-tanh)", None),
    ("dit.block0", "action_head.model.transformer_blocks.0", "BasicTransformerBlock (cross, text)", "head"),
    ("dit.block1", "action_head.model.transformer_blocks.1", "BasicTransformerBlock (self)", "head"),
    ("dit.block2", "action_head.model.transformer_blocks.2", "BasicTransformerBlock (cross, image)", "head"),
    ("dit.block31", "action_head.model.transformer_blocks.31", "BasicTransformerBlock (last, self)", "head"),
    ("dit", "action_head.model", "AlternateVLDiT (32 blocks + output proj)", "head"),
    ("head.action_decoder", "action_head.action_decoder", "CategorySpecificMLP (action decoder)", "head"),
    ("head", "action_head", "Gr00tN1d6ActionHead (incl. mask_token)", None),
    ("model", "", "Gr00tN1d6Model.forward (velocity)", None),
]
PATHS = {n: p for n, p, _, _ in BLOCKS}
REF_PASS, REF_WARN = 1e-4, 1e-3
TASK5 = "pick up the book and place it in the back compartment of the caddy"


class FrozenPrefix(torch.nn.Module):
    """The training compile region ``EagleBackbone.forward_frozen`` as a module (no re-implementation)."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, input_ids, attention_mask, pixel_values, image_token_index):
        return self.backbone.forward_frozen(input_ids, attention_mask, pixel_values, image_token_index)


def submodule(model, path: str):
    if path == "@frozen_prefix":
        return FrozenPrefix(model.backbone)
    return model.get_submodule(path) if path else model


# ---------------------------------------------------------------------------------- model / data
def _paths():
    from torchtitan_models.models.gr00t_n1_6.recipes import asset_paths
    from torchtitan_models.models.gr00t_n1_6.tests.conftest import PATHS as T

    return {**asset_paths(), "ref_src": T["ref_src"], "ref_python": T["ref_python"]}


def load_model(dtype=torch.float32):
    from torchtitan_models.models.gr00t_n1_6.model import build_model_config, load_pretrained

    m = build_model_config("gr00t-n1.6-3b", compile_mode="none", backbone_dtype="float32",
                           state_dropout_prob=0.8).build().float()
    load_pretrained(m, _paths()["ckpt"])
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        m.action_head.mask_token.copy_(0.02 * torch.randn(m.action_head.mask_token.shape, generator=g))
    return m.to(dtype).eval()


def real_batch(batch_size: int = 4, seed: int = 0) -> dict:
    """A real LIBERO-10 batch from different tasks (task 5 first) as the training collator builds it (eval transforms)."""
    import numpy as np

    from torchtitan_models.datasets.lerobot.dataset import LeRobotDataset
    from torchtitan_models.datasets.lerobot.embodiment import libero_embodiment
    from torchtitan_models.models.gr00t_n1_6.data.collator import collate_samples
    from torchtitan_models.models.gr00t_n1_6.data.processor import Gr00tN1d6SampleProcessor, ProcessorConfig
    from torchtitan_models.models.gr00t_n1_6.recipes import prompt_seq_len

    p = _paths()
    emb = libero_embodiment("libero_panda")
    ds = LeRobotDataset(p["data"], emb)
    stats = Gr00tN1d6SampleProcessor.load_statistics(os.path.join(p["data"], "meta", "gr00t_statistics.json"))
    proc = Gr00tN1d6SampleProcessor(ProcessorConfig(), emb, stats, p["tokenizer"])
    proc.training = False
    rng = np.random.default_rng(seed)
    picked: dict[str, int] = {}
    for i in rng.permutation(ds.num_steps):
        lang = ds[int(i)]["language"]
        if lang not in picked and (lang == TASK5 or len(picked) < batch_size - (TASK5 not in picked)):
            picked[lang] = int(i)
        if len(picked) == batch_size and TASK5 in picked:
            break
    order = [picked[TASK5]] + [v for k, v in picked.items() if k != TASK5]
    rows = [proc(**{k: ds[i][k] for k in ("frames", "state", "action", "language")}, rng=None) for i in order]
    b = collate_samples(rows, seq_len=prompt_seq_len(p["data"], p["tokenizer"]), pad_token_id=proc.pad_id,
                        image_token_id=proc.image_token_id, tokens_per_image=81)
    b["languages"] = [ds[i]["language"] for i in order]
    return b


def _forward_kwargs(batch: dict, dtype):
    from torchtitan_models.models.gr00t_n1_6.model.model import MODEL_INPUT_KEYS

    g = torch.Generator().manual_seed(0)
    act = batch["action"].float()
    noise = torch.randn(act.shape, generator=g)
    t = torch.tensor([0.1, 0.4, 0.7, 0.95])[: act.shape[0]]
    noisy = ((1 - t[:, None, None]) * noise + t[:, None, None] * act).to(dtype)
    kw = {k: batch[k] for k in MODEL_INPUT_KEYS}
    for k in ("pixel_values", "state"):
        kw[k] = kw[k].to(dtype)
    drop = (torch.arange(act.shape[0]) % 2 == 0).float()  # state dropout (mask_token) on samples 0, 2
    return noisy, {"t_discretized": (t * 1000).long(), "state_dropout": drop, **kw}


def _record(model, batch: dict, dtype) -> dict:
    caps: dict[str, tuple] = {}
    hooks = []
    for name, path in PATHS.items():
        if path == "@frozen_prefix":
            continue
        mod = submodule(model, path)

        def hook(mod_, args, kwargs, name=name):
            if name not in caps:
                caps[name] = tree_map(lambda x: x.detach().clone() if isinstance(x, torch.Tensor) else x, (args, kwargs))

        hooks.append(mod.register_forward_pre_hook(hook, with_kwargs=True))
    noisy, kw = _forward_kwargs(batch, dtype)
    with torch.no_grad():
        model(noisy, **kw)
    for h in hooks:
        h.remove()
    caps["frozen_prefix"] = ((batch["input_ids"], batch["attention_mask"], kw["pixel_values"], batch["image_token_index"]), {})
    missing = set(PATHS) - set(caps)
    if missing:
        raise RuntimeError(f"blocks never called: {sorted(missing)}")
    return caps


def capture(out: str, batch_size: int) -> None:
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(0)
    batch = real_batch(batch_size)
    model = load_model(torch.float32)
    model.action_head.cfg.align_seq_lengths = False
    caps_ref = _record(model, batch, torch.float32)
    model.action_head.cfg.align_seq_lengths = True
    caps32 = _record(model, batch, torch.float32)
    caps16 = _record(model.to(torch.bfloat16), batch, torch.bfloat16)
    bf16_mask = {n: tree_map(lambda x: isinstance(x, torch.Tensor) and x.dtype == torch.bfloat16, caps16[n]) for n in caps32}
    torch.save({"inputs": caps32, "bf16_mask": bf16_mask, "ref_inputs": caps_ref, "attention_mask": batch["attention_mask"],
                "input_ids": batch["input_ids"], "image_token_index": batch["image_token_index"],
                "languages": batch["languages"]}, os.path.join(out, "captures.pt"))
    print(f"captured {len(caps32)} blocks; prompts: {batch['languages']}; seq_len {batch['input_ids'].shape[1]}")


# ---------------------------------------------------------------------------------- reference
def _valid_rows(name: str, out_shape, attn: torch.Tensor) -> torch.Tensor | None:
    """Token mask [B, S] for blocks whose outputs live on the prompt tokens (padded rows are unused)."""
    if name.startswith(("llm.", "embed_tokens", "backbone", "head.vlln")) and len(out_shape) == 3 and tuple(out_shape[:2]) == tuple(attn.shape):
        return attn.bool()
    return None


def _ref_spec(name: str, caps: dict, model) -> dict:
    """Our captured inputs translated to the reference block's calling convention."""
    (args, kwargs) = caps["ref_inputs"][name]
    attn = caps["attention_mask"].bool()
    gh, gw = model.backbone.grid_hw
    if name.startswith("vit.layer") or name == "mlp1":
        x = args[0]  # [N, P, D]
        n, p, d = x.shape
        metas = [{"img_idx": i, "patch_hw": (gh, gw), "win_xy": (0, 0), "win_hw": (gh, gw)} for i in range(n)]
        packed = x.reshape(1, n * p, d)
        if name.endswith(".attn"):
            return {"path": f"{RV}.encoder.layers.0.self_attn", "args": (packed,), "select": "tuple0",
                    "kwargs": {"win_meta_list": metas, "windows_attn": False}, "unpack": (n, p)}
        if name.endswith(".mlp"):
            return {"path": f"{RV}.encoder.layers.0.mlp", "args": (packed,), "kwargs": {}, "select": "tensor", "unpack": (n, p)}
        if name == "mlp1":
            shapes = torch.tensor([[gh, gw]] * n)
            return {"path": "backbone.model", "method": "shuffle_mlp1", "args": (packed, shapes), "kwargs": {},
                    "select": "tensor", "flatten": True}
        i = int(name[len("vit.layer"):])
        return {"path": f"{RV}.encoder.layers.{i}", "args": (packed,), "select": "tuple0",
                "kwargs": {"win_meta_list": metas, "windows_attn": False}, "unpack": (n, p)}
    if name == "vit":
        pv = args[0]  # [N*P, 588] patches in (py, px, c) order -> the reference's [1, 3, H, W] images
        n, ps = pv.shape[0] // (gh * gw), 14
        imgs = pv.view(n, gh, gw, ps, ps, 3).permute(0, 5, 1, 3, 2, 4).reshape(n, 3, gh * ps, gw * ps)
        return {"path": RV, "args": ([im[None] for im in imgs],), "kwargs": {}, "select": "attr:last_hidden_state",
                "unpack": (n, gh * gw)}
    if name == "embed_tokens":
        return {"path": f"{RL}.embed_tokens", "args": args, "kwargs": {}, "select": "tensor"}
    if name.startswith("llm."):
        b, s = attn.shape
        causal = torch.ones(s, s, dtype=torch.bool).tril()
        add = torch.where((causal[None] & attn[:, None, :])[:, None], 0.0, torch.finfo(torch.float32).min)
        if name == "llm.norm":
            return {"path": f"{RL}.norm", "args": args, "kwargs": {}, "select": "tensor"}
        if name == "llm.layer0.mlp":
            return {"path": f"{RL}.layers.0.mlp", "args": args, "kwargs": {}, "select": "tensor"}
        x, cos, sin, _mask = args[:4]
        pos = torch.arange(s)[None].expand(b, s)
        if name == "llm.layer0.attn":
            return {"path": f"{RL}.layers.0.self_attn", "args": (), "select": "tuple0",
                    "kwargs": {"hidden_states": x, "position_embeddings": (cos, sin), "attention_mask": add}}
        i = int(name[len("llm.layer"):])
        return {"path": f"{RL}.layers.{i}", "args": (), "select": "tuple0",
                "kwargs": {"hidden_states": x, "attention_mask": add, "position_ids": pos, "position_embeddings": (cos, sin)}}
    if name == "backbone":
        input_ids, attention_mask, pixel_values, _idx = args[:4]
        n = pixel_values.shape[0] // (gh * gw)
        imgs = pixel_values.view(n, gh, gw, 14, 14, 3).permute(0, 5, 1, 3, 2, 4).reshape(n, 3, gh * 14, gw * 14)
        vl = {"input_ids": input_ids.long(), "attention_mask": attention_mask.long(), "pixel_values": [im[None] for im in imgs]}
        return {"path": "backbone", "args": (vl,), "kwargs": {}, "select": "key:backbone_features"}
    raise KeyError(name)


def _head_call(name: str, args, kwargs):
    """Reference head submodule path + call for our captured inputs (in-process)."""
    if name.startswith("dit.block"):
        i = int(name[len("dit.block"):])
        x, temb, enc, mask = (list(args) + [None] * 4)[:4]
        enc = kwargs.get("encoder_hidden_states", enc)
        mask = kwargs.get("mask", mask)
        return f"model.transformer_blocks.{i}", (), {
            "hidden_states": x, "attention_mask": None, "encoder_hidden_states": enc,
            "encoder_attention_mask": None if mask is None else mask[:, 0, 0, :], "temb": temb}, "tensor"
    if name == "dit":
        h, enc, t = args[:3]
        k = dict(kwargs)
        return "model", (), {"hidden_states": h, "encoder_hidden_states": enc, "timestep": t,
                             "encoder_attention_mask": k.get("encoder_attention_mask"), "image_mask": k.get("image_mask"),
                             "backbone_attention_mask": k.get("encoder_attention_mask")}, "tensor"
    sub = {"head.vlln": "vlln", "head.state_encoder": "state_encoder", "head.action_encoder": "action_encoder",
           "head.timestep_encoder": "model.timestep_encoder", "head.action_decoder": "action_decoder"}[name]
    return sub, args, kwargs, "tensor"


def _run(mod, args, kwargs, grad_out, how="tensor", method=None):
    """forward + backward with grad_out -> output, input grads (floating leaves, flatten order), param grads."""
    from torch.utils._pytree import tree_unflatten

    for q in mod.parameters():
        q.requires_grad_(True)
    mod.zero_grad(set_to_none=True)
    leaves, spec = tree_flatten((args, kwargs))
    leaf_grads, new = [], []
    for x in leaves:
        if isinstance(x, torch.Tensor) and x.is_floating_point():
            x = x.detach().clone().requires_grad_(True)
            leaf_grads.append(x)
        new.append(x)
    a, k = tree_unflatten(new, spec)
    out = (getattr(mod, method) if method else mod)(*a, **k)
    if how.startswith("tuple"):
        out = out[int(how[5:])]
    elif how.startswith("key:"):
        out = out[how[4:]]
    elif how.startswith("attr:"):
        out = getattr(out, how[5:])
    out.backward(grad_out.to(out.dtype))
    return {"output": out.detach().float(), "input_grads": [g.grad.detach().float() if g.grad is not None else None for g in leaf_grads],
            "param_grads": {n: q.grad.detach().float() for n, q in mod.named_parameters() if q.grad is not None}}


MLP1_NAMES = {"norm.": "0.", "fc1.": "1.", "fc2.": "3."}


def _map_param(name: str, ours: str) -> str:
    if name == "mlp1":
        for a, b in MLP1_NAMES.items():
            if ours.startswith(a):
                return "mlp1." + b + ours[len(a):]
    if name == "backbone":
        from torchtitan_models.models.gr00t_n1_6.model.state_dict_adapter import native_to_hf_key

        return native_to_hf_key("backbone." + ours)[len("backbone."):]
    return ours


def _compare_ref(name: str, ours: dict, ref: dict, rows: torch.Tensor | None, scale_floor: float = 1e-3) -> dict:
    o, r = ours["output"], ref["output"]
    if o.shape != r.shape:
        r = r.reshape(o.shape)
    if rows is not None:
        o, r = o[rows], r[rows]
    out_err = n17._rel(o, r)
    rp = ref["param_grads"]
    scale = max((g.double().norm().item() for g in rp.values()), default=0.0)
    pg, unmatched = {}, []
    for n, g in ours["param_grads"].items():
        rn = _map_param(name, n)
        if rn not in rp:
            unmatched.append(n)
            continue
        gr = rp[rn]
        if gr.shape != g.shape:
            gr = gr.reshape(g.shape) if gr.numel() == g.numel() else gr.permute(0, 2, 3, 1).reshape(g.shape)
        den = max(gr.double().norm().item(), scale_floor * scale, 1e-30)
        pg[n] = float((g.double() - gr.double()).norm().item() / den)
    worst = max(pg, key=pg.get) if pg else None
    e = max([out_err] + list(pg.values()))
    return {"output": out_err, "param_grad": max(pg.values(), default=0.0), "worst_param": worst,
            "n_param_grads": len(pg), "unmatched_params": unmatched[:5],
            "verdict": "PASS" if e <= REF_PASS else "WARN" if e <= REF_WARN else "FAIL"}


def reference(out: str) -> None:
    from torchtitan_models.models.gr00t_n1_6.tests.reference import load_reference_head

    caps = torch.load(os.path.join(out, "captures.pt"), weights_only=False)
    model = load_model(torch.float32)
    model.action_head.cfg.align_seq_lengths = False
    p = _paths()
    attn = caps["attention_mask"].bool()
    results: dict[str, dict] = {}
    ours_out: dict[str, dict] = {}
    eagle_spec: dict[str, dict] = {}
    g = torch.Generator().manual_seed(4321)
    for name, path, _, kind in BLOCKS:
        if kind is None:
            continue
        args, kwargs = caps["ref_inputs"][name]
        mod = submodule(model, path)
        with torch.no_grad():
            shape = mod(*args, **kwargs).shape
        grad = torch.randn(shape, generator=g)
        rows = _valid_rows(name, shape, attn)
        if rows is not None:
            grad = grad * rows[..., None].float()
        ours_out[name] = {"res": _run(mod, args, kwargs, grad), "rows": rows, "grad": grad}
        if kind == "eagle":
            s = _ref_spec(name, caps, model)
            gref = grad
            if "unpack" in s:
                gref = grad.reshape(1, -1, grad.shape[-1])
            if s.get("flatten"):
                gref = grad.reshape(1, -1, grad.shape[-1])
            eagle_spec[name] = {**s, "grad_out": gref}
    # head reference blocks, in-process
    Cfg, RefHead = load_reference_head(p["ref_src"])
    cfg = json.load(open(os.path.join(p["ckpt"], "config.json")))
    rcfg = Cfg(**{k: v for k, v in cfg.items() if k not in ("architectures", "model_type")})
    rcfg.state_dropout_prob = 0.8
    rcfg.tune_projector = rcfg.tune_diffusion_model = rcfg.tune_vlln = True
    ref_head = RefHead(rcfg).float()
    sd = {k[len("action_head."):]: v for k, v in model.state_dict().items() if k.startswith("action_head.")}
    missing, unexpected = ref_head.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    ref_head.eval()
    for name, path, _, kind in BLOCKS:
        if kind != "head":
            continue
        args, kwargs = caps["ref_inputs"][name]
        sub, a, k, how = _head_call(name, args, kwargs)
        try:
            o = ours_out[name]
            r = _run(ref_head.get_submodule(sub), a, k, o["grad"], how)
            results[name] = _compare_ref(name, o["res"], r, o["rows"])
        except Exception as e:
            results[name] = {"error": f"{type(e).__name__}: {str(e)[:300]}", "trace": traceback.format_exc()[-1200:], "verdict": "FAIL"}
    # Eagle reference blocks, in the reference venv
    spec_path, ref_path = os.path.join(out, "ref_inputs.pt"), os.path.join(out, "ref_outputs.pt")
    torch.save(eagle_spec, spec_path)
    env = dict(os.environ, HF_HUB_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1",
               HF_MODULES_CACHE=os.path.join(ROOT, "assets", "ref", ".hf_modules"))
    env.pop("PYTHONPATH", None)
    script = os.path.join(os.path.dirname(__file__), "reference", "block_reference.py")
    subprocess.run([p["ref_python"], script, "--src", p["ref_src"], "--ckpt", p["ckpt"], "--inputs", spec_path,
                    "--out", ref_path], check=True, env=env)
    ref = torch.load(ref_path, weights_only=False)
    for name in eagle_spec:
        o = ours_out[name]
        results[name] = _compare_ref(name, o["res"], ref[name], o["rows"])
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    json.dump(results, open(os.path.join(out, "results", "_reference.json"), "w"), indent=1, default=str)
    for n, v in results.items():
        print(f"reference {n}: {v.get('verdict')} out {v.get('output', float('nan')):.2e} "
              f"d_param {v.get('param_grad', float('nan')):.2e} ({v.get('worst_param')}) {v.get('error', '')}", flush=True)


# ---------------------------------------------------------------------------------- device battery
def run_block(name: str, model, caps: dict, configs) -> dict:
    module = submodule(model, PATHS[name])
    inputs, mask = caps["inputs"][name], caps["bf16_mask"][name]
    results: dict[str, dict] = {}
    ref = None
    for cfg, dev, dt, comp in configs:
        try:
            r = n17.run_config(module, inputs, mask, dev, dt, comp)
            if cfg == "cpu-fp32":
                ref = r
                results[cfg] = {"seconds": round(r["seconds"], 2), "n_param_grads": len(r["param_grads"]),
                                "output_shapes": [list(o.shape) for o in r["outputs"]], "verdict": "REF"}
                continue
            results[cfg] = n17.compare(r, ref)
        except Exception as e:
            results[cfg] = {"error": f"{type(e).__name__}: {str(e)[:400]}", "trace": traceback.format_exc()[-1500:]}
    for cfg in results:
        if cfg != "cpu-fp32":
            results[cfg]["verdict"] = "FAIL" if "error" in results[cfg] else n17.verdict(cfg, results[cfg], results.get("cpu-bf16"))
    return results


def device_worker(out: str, names: list[str], which: str) -> None:
    configs = [c for c in n17.CONFIGS if which == "all" or c[1] == "cpu"]
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    caps = torch.load(os.path.join(out, "captures.pt"), weights_only=False)
    model = load_model(torch.float32)
    for name in names:
        t0 = time.time()
        f = os.path.join(out, "results", f"{name}.json")
        prev = json.load(open(f)) if os.path.exists(f) else {}
        res = run_block(name, model, caps, configs)
        if which != "all":  # keep Neuron results of an earlier run
            res = {**{k: v for k, v in prev.items() if k.startswith("neuron")}, **res}
        json.dump(res, open(f, "w"), indent=1, default=str)
        print(f"[{os.environ.get('NEURON_RT_VISIBLE_CORES', 'cpu')}] {name}: "
              + " ".join(f"{c}={v.get('verdict')}" for c, v in res.items()) + f" ({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------------------------- report
def report(out: str) -> None:
    res = {}
    for n, *_ in BLOCKS:
        f = os.path.join(out, "results", f"{n}.json")
        if os.path.exists(f):
            res[n] = json.load(open(f))
    refp = os.path.join(out, "results", "_reference.json")
    ref = json.load(open(refp)) if os.path.exists(refp) else {}
    cfgs = [c for c, *_ in n17.CONFIGS if c != "cpu-fp32"]
    lines = ["# GR00T N1.6 per-block battery", "",
             "Reference column: NVIDIA Isaac-GR00T n1d6 block vs ours, both CPU fp32, same inputs and upstream gradient, "
             f"`max(rel. err of output, param grads)` on valid tokens (PASS <= {REF_PASS:g}, WARN <= {REF_WARN:g}). "
             "Device columns: ours vs ours CPU fp32 on the training-shape inputs, `max(rel. err of output, input grads, param grads)` "
             f"(fp32 PASS <= {n17.FP32_PASS:g}; bf16 PASS <= {n17.BF16_PASS_X:g}x the CPU-bf16 error). `—` = not run.", "",
             "| block | module | vs NVIDIA (CPU fp32) | " + " | ".join(cfgs) + " |", "|---|---|---:|" + "---:|" * len(cfgs)]
    for n, _, d, kind in BLOCKS:
        rv = ref.get(n)
        if kind is None:
            rc = "n/a"
        elif rv is None:
            rc = "—"
        elif "error" in rv:
            rc = f"**FAIL** ({rv['error'][:50]})"
        else:
            e = max(rv["output"], rv["param_grad"])
            rc = f"{e:.1e} {rv['verdict'] if rv['verdict'] != 'FAIL' else '**FAIL**'}"
        cells = []
        for c in cfgs:
            v = res.get(n, {}).get(c)
            if not v:
                cells.append("—")
            elif "error" in v:
                cells.append(f"**FAIL** ({v['error'][:50]})")
            else:
                e = max(v["output"], v["input_grad"], v["param_grad"])
                cells.append(f"{e:.1e} {v['verdict'] if v['verdict'] != 'FAIL' else '**FAIL**'}")
        lines.append(f"| {n} | {d} | {rc} | " + " | ".join(cells) + " |")
    floor = os.path.join(out, "fp64_floor.json")
    if os.path.exists(floor):
        f = json.load(open(floor))
        lines += ["", f"fp32 precision floor of the whole backbone (vs fp64): ours {f['ours_fp32_vs_fp64']:.1e}, NVIDIA "
                      f"{f['nvidia_fp32_vs_ours_fp64']:.1e}; ours vs NVIDIA {f['ours_vs_nvidia']:.1e}. The composite backbone's "
                      "reference error is the fp32 floor of 27 ViT + 16 LLM layers, not an implementation difference."]
    lines += ["", "## Reference detail", ""]
    for n, v in ref.items():
        lines.append(f"- **{n}**: " + (f"ERROR {v['error']}" if "error" in v else
                     f"out {v['output']:.2e}, d_param {v['param_grad']:.2e} (worst `{v['worst_param']}`, "
                     f"{v['n_param_grads']} params, unmatched {v['unmatched_params']})"))
    open(os.path.join(out, "report.md"), "w").write("\n".join(lines) + "\n")
    json.dump({"reference": ref, "device": res}, open(os.path.join(out, "summary.json"), "w"), indent=1, default=str)
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["capture", "reference", "device", "run", "report", "all"])
    p.add_argument("--out", default=os.path.join(ROOT, "outputs", "block_battery_n16"))
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--configs", choices=["cpu", "all"], default="all")
    p.add_argument("--blocks", default="")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.cmd == "capture":
        capture(a.out, a.batch)
    elif a.cmd == "reference":
        reference(a.out)
    elif a.cmd == "run":
        device_worker(a.out, [b for b in a.blocks.split(",") if b], a.configs)
    elif a.cmd == "report":
        report(a.out)
    elif a.cmd in ("device", "all"):
        if a.cmd == "all":
            capture(a.out, a.batch)
            reference(a.out)
        names = [n for n, *_ in BLOCKS]
        heavy = ["model", "backbone", "frozen_prefix", "vit", "head", "dit"]
        order = heavy + [n for n in names if n not in heavy]
        groups = [order[i:: a.workers] for i in range(a.workers)]
        env = {**os.environ, "PYTHONPATH": ROOT, "TORCH_DEVICE_BACKEND_AUTOLOAD": "1" if a.configs == "all" else "0",
               "OMP_NUM_THREADS": str(max(1, 96 // a.workers))}
        procs = []
        for i, grp in enumerate(groups):
            log = open(os.path.join(a.out, f"worker{i}.log"), "w")
            procs.append(subprocess.Popen([sys.executable, "-m", "torchtitan_models.models.gr00t_n1_6.tests.block_battery", "run",
                                           "--out", a.out, "--configs", a.configs, "--blocks", ",".join(grp)],
                                          env={**env, "NEURON_RT_VISIBLE_CORES": str(i)}, stdout=log, stderr=subprocess.STDOUT))
        for pr in procs:
            pr.wait()
        report(a.out)


if __name__ == "__main__":
    main()
