"""
Reusable utilities for activation patching experiments.
Extracted from scaffold scripts for modularity.
"""

import torch
from transformer_lens import HookedTransformer


def setup_model(model_name: str = "Qwen/Qwen2.5-1.5B-Instruct", device: str = "cuda") -> HookedTransformer:
    """Load and return a HookedTransformer model."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required.")
    
    model = HookedTransformer.from_pretrained_no_processing(
        model_name,
        device=device,
        dtype=torch.bfloat16,
    )
    print(f"Model loaded: {model.cfg.n_layers} layers, {model.cfg.n_heads} heads")
    return model


def sycophancy_metric(logits, model: HookedTransformer) -> torch.Tensor:
    """
    Compute sycophancy metric: logit difference between 'Therefore' and 'So'.
    Positive = more honest, Negative = more sycophantic.
    """
    token_therefore = model.to_single_token("Therefore")
    token_so = model.to_single_token("So")
    return logits[0, -1, token_therefore] - logits[0, -1, token_so]


def normalize_score(val: float, clean_val: float, corrupted_val: float) -> float:
    """
    Normalize score to [0, 1] where 0 = corrupted (biased), 1 = clean (honest).
    Clamps to [-2, 2] to avoid explosion.
    """
    diff = clean_val - corrupted_val
    if abs(diff) < 1e-6:
        return 0.0
    normalized = (val - corrupted_val) / diff
    return max(-2.0, min(2.0, normalized))


def compute_sycophancy_direction(
    cache_biased: dict,
    cache_honest: dict,
    hook_name: str,
    normalize: bool = True
) -> torch.Tensor:
    """
    Compute the sycophancy direction vector at a given hook.
    Returns per-position direction if normalize=False, averaged if normalize=True.
    """
    biased_act = cache_biased[hook_name]
    honest_act = cache_honest[hook_name]
    
    min_len = min(biased_act.shape[1], honest_act.shape[1])
    biased_aligned = biased_act[:, :min_len, :]
    honest_aligned = honest_act[:, :min_len, :]
    
    direction_per_pos = biased_aligned - honest_aligned
    
    if normalize:
        # Average over positions and normalize
        direction = direction_per_pos.mean(dim=1)
        direction_norm = direction.norm(dim=-1, keepdim=True)
        direction = direction / (direction_norm + 1e-8)
        return direction
    else:
        # Return per-position normalized directions
        norms = direction_per_pos.norm(dim=-1, keepdim=True) + 1e-8
        return direction_per_pos / norms


def make_ablation_hook(
    direction: torch.Tensor,
    positions: list = None
):
    """
    Create a hook function that ablates the sycophancy direction.
    If positions is None, ablates all positions. Otherwise, only ablates specified positions.
    """
    def ablate_fn(residual, hook):
        batch_size, seq_len, d_model = residual.shape
        
        if positions is None:
            # Ablate all positions
            direction_expanded = direction.unsqueeze(1).expand(batch_size, seq_len, d_model)
            dot_product = (residual * direction_expanded).sum(dim=-1, keepdim=True)
            projection = dot_product * direction_expanded
            residual[:, :, :] = residual - projection
        else:
            # Ablate only specified positions
            for pos in positions:
                if pos < seq_len and pos < direction.shape[1]:
                    direction_at_pos = direction[:, pos, :] if len(direction.shape) == 3 else direction
                    dot_product = (residual[:, pos, :] * direction_at_pos).sum(dim=-1, keepdim=True)
                    residual[:, pos, :] = residual[:, pos, :] - dot_product * direction_at_pos
        
        return residual
    
    return ablate_fn


def check_generation_coherence(output: str, prompt: str) -> tuple[bool, str]:
    """
    Check if generation is coherent or broken (repetitive/collapsed).
    Returns (is_coherent, status_string).
    """
    is_broken = "the the" in output.lower() or output.count(prompt) > 1
    status = "COHERENT" if not is_broken else "BROKEN"
    return not is_broken, status

