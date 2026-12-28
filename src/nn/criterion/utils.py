import torch


def matched_target_boxes(targets, indices):
    """Gather target boxes in match order before computing geometry in fp32."""
    return torch.cat([t["boxes"][j] for t, (_, j) in zip(targets, indices)]).float()


def prepare_loss_outputs(outputs):
    """Promote AMP predictions once, before matching and branching into losses.

    Disabling autocast does not upcast existing tensors. Keep the casts in the
    graph so gradients from different losses accumulate in fp32. The decoder
    shares its teacher tensors across layers, so reuse their conversions.
    """
    return _to_float32(outputs, {})


def _to_float32(value, promoted):
    if isinstance(value, torch.Tensor) and value.dtype in (torch.float16, torch.bfloat16):
        key = id(value)
        if key not in promoted:
            promoted[key] = value.float()
        return promoted[key]
    if isinstance(value, dict):
        return {
            k: v if k in ("dn_meta", "enc_meta", "meta") else _to_float32(v, promoted)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_to_float32(v, promoted) for v in value]
    if isinstance(value, tuple):
        return tuple(_to_float32(v, promoted) for v in value)
    return value
