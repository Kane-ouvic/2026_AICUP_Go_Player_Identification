"""Load the KataGo HumanSL training checkpoint and run its policy head in PyTorch."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

import kgfeat as K  # noqa: F401  (sets sys.path for the KataGo python package and the packaging shim)
import modelconfigs  # noqa: E402
from model_pytorch import Model  # noqa: E402

import gopaths as GP  # noqa: E402

CKPT = GP.path("humansl_ckpt")  # b18c384nbt-humanv0.ckpt from the KataGo v1.15.0 release
CKPT_SHA256 = "84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27"
POLICY_MAIN = 0
POLICY_SHORTTERM_OPT = 5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def read_checkpoint(path: Path = CKPT, verify: bool = True):
    if verify:
        got = sha256_file(path)
        if got != CKPT_SHA256:
            raise RuntimeError(f"checkpoint sha256 {got} != {CKPT_SHA256}")
    # weights_only unpickler, extended one global at a time from a vetted list of plain data containers
    # (the training-metrics dicts in KataGo checkpoints use collections.defaultdict). Anything else -> refuse.
    import builtins
    import collections
    import re as _re
    vetted = {
        "collections.defaultdict": collections.defaultdict, "collections.OrderedDict": collections.OrderedDict,
        "builtins.float": builtins.float, "builtins.int": builtins.int, "builtins.list": builtins.list,
        "builtins.dict": builtins.dict, "builtins.set": builtins.set, "builtins.tuple": builtins.tuple,
        "builtins.str": builtins.str, "builtins.bool": builtins.bool,
        "numpy.core.multiarray.scalar": np.core.multiarray.scalar, "numpy.dtype": np.dtype,
    }
    for t in ("float64", "float32", "int64", "int32", "bool"):
        cls = type(np.dtype(t))
        vetted[f"numpy.dtypes.{cls.__name__}"] = cls
    allowed = []
    for _ in range(len(vetted) + 1):
        try:
            with torch.serialization.safe_globals(allowed):
                state = torch.load(path, map_location="cpu", weights_only=True)
            mode = "weights_only" + ("+" + ",".join(sorted(f"{a.__module__}.{a.__name__}" for a in allowed)) if allowed else "")
            return state, mode
        except Exception as exc:  # noqa: BLE001
            m = _re.search(r"Unsupported global: GLOBAL ([\w.]+)", str(exc))
            name = m.group(1) if m else None
            if name is None or name not in vetted or vetted[name] in allowed:
                raise RuntimeError(f"weights_only load refused (global {name}): {str(exc)[:400]}") from exc
            allowed.append(vetted[name])
    raise RuntimeError("weights_only load: too many globals")


def clean_state_dict(sd: dict) -> dict:
    """KataGo load_model.load_model_state_dict: strip 'module.' and drop obsolete score-belief keys."""
    out = {}
    for key, value in sd.items():
        k = key
        while k.startswith("module."):
            k = k[7:]
        if "score_belief_offset_vector" in k or "score_belief_offset_bias_vector" in k or "score_belief_parity_vector" in k:
            continue
        out[k] = value
    return out


def build_model(state: dict, which: str = "model") -> Model:
    config = state["config"]
    model = Model(config, 19)
    model.initialize()
    if which == "model":
        sd = clean_state_dict(state["model"])
    elif which == "swa":
        if "swa_model" not in state:
            raise KeyError("checkpoint has no swa_model")
        raw = state["swa_model"]
        sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in raw.items() if k != "n_averaged"}
        sd = clean_state_dict(sd)
    else:
        raise ValueError(which)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"state dict mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    model.eval()
    return model


def config_summary(config: dict) -> dict:
    keys = ("version", "norm_kind", "trunk_num_channels", "mid_num_channels", "activation", "trunk_normless",
            "has_intermediate_head", "intermediate_head_blocks", "initial_conv_1x1")
    out = {k: config.get(k) for k in keys}
    out["num_blocks"] = len(config.get("block_kind", []))
    out["block_kinds"] = sorted({b[1] for b in config.get("block_kind", [])})
    out["metadata_encoder"] = config.get("metadata_encoder")
    out["num_bin_inputs"] = modelconfigs.get_num_bin_input_features(config)
    out["num_global_inputs"] = modelconfigs.get_num_global_input_features(config)
    return out


def policy_forward(model: Model, x_spatial: torch.Tensor, x_global: torch.Tensor, x_meta: torch.Tensor) -> torch.Tensor:
    """Policy logits (N, num_policy_outputs, 362) without running the value head."""
    mask = x_spatial[:, 0:1, :, :].contiguous()
    mask_sum_hw = torch.sum(mask, dim=(2, 3), keepdim=True)
    mask_sum = torch.sum(mask)
    out = model.conv_spatial(x_spatial) + model.linear_global(x_global).unsqueeze(-1).unsqueeze(-1)
    out = out + model.metadata_encoder.forward(x_meta, None).unsqueeze(-1).unsqueeze(-1)
    for block in model.blocks:
        out = block(out, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum, extra_outputs=None)
    out = model.norm_trunkfinal(out, mask=mask, mask_sum=mask_sum)
    out = model.act_trunkfinal(out)
    return model.policy_head(out, mask=mask, mask_sum_hw=mask_sum_hw, mask_sum=mask_sum, extra_outputs=None)


def legal_mask_torch(xs: torch.Tensor) -> torch.Tensor:
    """(N,22,19,19) float/bool inputs -> (N,362) bool legal (empty, not ko, not suicide; pass legal)."""
    b = xs > 0.5
    own, oth, l1, ko = b[:, 1], b[:, 2], b[:, 3], b[:, 6]
    empty = ~(own | oth)

    def nb_any(a):
        p = torch.nn.functional.pad(a.float().unsqueeze(1), (1, 1, 1, 1)).squeeze(1) > 0.5
        return p[:, :-2, 1:-1] | p[:, 2:, 1:-1] | p[:, 1:-1, :-2] | p[:, 1:-1, 2:]

    saves = nb_any(empty) | nb_any(oth & l1) | nb_any(own & ~l1)
    legal = (empty & ~ko & saves).reshape(xs.shape[0], -1)
    return torch.cat([legal, torch.ones(xs.shape[0], 1, dtype=torch.bool, device=xs.device)], dim=1)


def masked_log_softmax(logits: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(logits.float().masked_fill(~legal, float("-inf")), dim=-1)


def unpack_bits_torch(packed: torch.Tensor) -> torch.Tensor:
    """(N,22,46) uint8 (np.packbits big-endian) -> (N,22,19,19) float32 on the same device."""
    shifts = torch.arange(7, -1, -1, device=packed.device, dtype=torch.uint8)
    bits = (packed.unsqueeze(-1) >> shifts) & 1
    bits = bits.reshape(packed.shape[0], packed.shape[1], -1)[:, :, :361]
    return bits.reshape(packed.shape[0], packed.shape[1], 19, 19).float()


def meta_table(profiles) -> np.ndarray:
    """(len(profiles), 192) metadata rows for rank profiles such as '3d' or '10k'."""
    return np.stack([K.meta_row(p) for p in profiles]).astype(np.float32)
