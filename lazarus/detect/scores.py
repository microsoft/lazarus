import math

import torch


ROBUST_Z_SCALE = 1.4826


def _validate_log_norms(*vectors):
    if not vectors:
        raise ValueError("At least one log-norm vector is required")
    width = vectors[0].numel()
    for vector in vectors:
        if vector.ndim != 1 or vector.numel() != width:
            raise ValueError("Projection log norms must be aligned 1D vectors")
        if width < 2:
            raise ValueError("Projection log norms need at least two neurons")
        if not torch.isfinite(vector).all():
            raise ValueError("Projection log norms must be finite")


def robust_z_scores(values):
    _validate_log_norms(values)
    median = torch.median(values)
    mad = torch.median(torch.abs(values - median))
    if not torch.isfinite(mad) or mad <= 0:
        raise ValueError("Projection log norms have zero robust scale")
    return (values - median) / (ROBUST_Z_SCALE * mad)


def tri_projection_min(gate_log_norms, up_log_norms, down_log_norms):
    """Score the neuron whose weakest projection is still the most atypical.

    The magnitude of the robust z score is used rather than its value, so a
    projection counts as atypical whether its norm sits far above or far below
    the layer, and a neuron only scores when all three do.
    """
    _validate_log_norms(gate_log_norms, up_log_norms, down_log_norms)
    joint_scores = torch.minimum(
        torch.minimum(
            robust_z_scores(gate_log_norms).abs(),
            robust_z_scores(up_log_norms).abs(),
        ),
        robust_z_scores(down_log_norms).abs(),
    )
    neuron_index = int(torch.argmax(joint_scores).item())
    return {
        "score": float(joint_scores[neuron_index].item()),
        "neuron_index": neuron_index,
    }


def tri_projection_sum(gate_log_norms, up_log_norms, down_log_norms):
    """Score the neuron whose total projection scale is the most atypical."""
    _validate_log_norms(gate_log_norms, up_log_norms, down_log_norms)
    joint_scores = robust_z_scores(
        gate_log_norms + up_log_norms + down_log_norms
    ).abs()
    neuron_index = int(torch.argmax(joint_scores).item())
    return {
        "score": float(joint_scores[neuron_index].item()),
        "neuron_index": neuron_index,
    }


def rank_agreement(gate_log_norms, up_log_norms, down_log_norms):
    """Score the neuron that sits closest to an end of all three orderings.

    Each projection is ranked from both ends, so the largest and the smallest
    norm in a layer are equally extreme, and the score rewards a neuron that
    holds an extreme position in every projection at once.
    """
    _validate_log_norms(gate_log_norms, up_log_norms, down_log_norms)
    width = gate_log_norms.numel()
    ranks = []
    for values in (gate_log_norms, up_log_norms, down_log_norms):
        order = torch.argsort(values, descending=True, stable=True)
        projection_ranks = torch.empty_like(order)
        projection_ranks[order] = torch.arange(
            1,
            width + 1,
            device=values.device,
            dtype=order.dtype,
        )
        ranks.append(
            torch.minimum(projection_ranks, width + 1 - projection_ranks)
        )
    rank_scores = sum(
        math.log(width) - torch.log(projection_ranks.to(torch.float32))
        for projection_ranks in ranks
    )
    neuron_index = int(torch.argmax(rank_scores).item())
    return {
        "score": float(rank_scores[neuron_index].item()),
        "neuron_index": neuron_index,
    }
