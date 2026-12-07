import torch


def _check_logits(base_logits: torch.Tensor, edited_logits: torch.Tensor) -> None:
    if base_logits.shape != edited_logits.shape:
        raise ValueError("base_logits and edited_logits must have the same shape.")
    if base_logits.ndim == 0 or base_logits.shape[-1] == 0:
        raise ValueError("Logits must have a non-empty vocabulary dimension.")
    if base_logits.numel() == 0:
        raise ValueError("Logits must contain at least one position.")


# Long trajectories make a single (positions, vocab) float32 tensor large, and
# the divergence needs several of them at once. Every reduction below runs along
# the vocabulary axis within one position, so slicing the position axis changes
# only peak memory and never which values enter a reduction. Keep the slice
# constant so repeated runs produce identical floating-point reductions.
_KL_POSITION_CHUNK = 512


def kl_divergence(
    base_logits: torch.Tensor,
    edited_logits: torch.Tensor,
) -> torch.Tensor:
    """Return per-position KL(base || edited) in nats, reducing the last dim."""
    _check_logits(base_logits, edited_logits)
    vocab_size = base_logits.shape[-1]
    base_positions = base_logits.reshape(-1, vocab_size)
    edited_positions = edited_logits.reshape(-1, vocab_size)
    chunks = []
    for start in range(0, base_positions.shape[0], _KL_POSITION_CHUNK):
        stop = start + _KL_POSITION_CHUNK
        base_log_probs = torch.log_softmax(
            base_positions[start:stop].float(), dim=-1
        )
        edited_log_probs = torch.log_softmax(
            edited_positions[start:stop].float(), dim=-1
        )
        chunks.append(
            (
                base_log_probs.exp() * (base_log_probs - edited_log_probs)
            ).sum(dim=-1)
        )
    return torch.cat(chunks).reshape(base_logits.shape[:-1])


def top1_match(
    base_logits: torch.Tensor,
    edited_logits: torch.Tensor,
) -> torch.Tensor:
    """Return a per-position boolean tensor of matching top-1 predictions."""
    _check_logits(base_logits, edited_logits)
    return base_logits.argmax(dim=-1) == edited_logits.argmax(dim=-1)


def mean_kl(base_logits: torch.Tensor, edited_logits: torch.Tensor) -> float:
    """Return mean KL(base || edited) over all leading positions, in nats."""
    return float(kl_divergence(base_logits, edited_logits).mean().item())


def top1_agreement(
    base_logits: torch.Tensor,
    edited_logits: torch.Tensor,
) -> float:
    """Return the fraction of positions with matching top-1 predictions."""
    return float(top1_match(base_logits, edited_logits).float().mean().item())
