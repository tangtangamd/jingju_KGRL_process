"""
V7 decoder extensions: RotatE decoder + IS_INVERSE parameter sharing for ComplEx.

RotatE models relations as rotations in complex space: score = -||h ◦ r - t||
where |r_i| = 1 (pure rotation). Covers symmetry, inversion, composition patterns.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from v6_model.models.decoder import ComplEx


class RotatE(nn.Module):
    """RotatE scoring function for link prediction.

    RotatE: score(h, r, t) = -||h ◦ r - t||₂
    where h, r, t are complex-valued (2*d real dims = d complex dims),
    and each complex component of r has modulus 1.
    """

    def __init__(self, num_relations: int, dim: int):
        super().__init__()
        self.dim = dim  # Complex dimension (real representation is 2*dim)
        # Relation embeddings: [R, dim] — phase angles in radians
        self.rel_phase = nn.Parameter(torch.FloatTensor(num_relations, dim))
        nn.init.uniform_(self.rel_phase, 0, 2 * torch.pi)

    @property
    def rel_emb(self):
        """Convert phase angles to unit-modulus complex numbers: [R, dim*2]."""
        return torch.cat([torch.cos(self.rel_phase), torch.sin(self.rel_phase)], dim=-1)

    def _get_complex(self, x):
        """Split [..., dim*2] into (real, imag) pair of [..., dim] each."""
        d = self.dim
        return x[..., :d], x[..., d:]

    def forward(self, node_emb, head, rel, tail):
        """Score triples (h, r, t). Returns [B]."""
        d = self.dim
        h_re, h_im = self._get_complex(node_emb[head])
        r_re, r_im = self._get_complex(self.rel_emb[rel])
        t_re, t_im = self._get_complex(node_emb[tail])

        # Complex Hadamard product: h ◦ r
        hr_re = h_re * r_re - h_im * r_im
        hr_im = h_re * r_im + h_im * r_re

        # Euclidean distance: ||h ◦ r - t||
        dist = torch.sqrt((hr_re - t_re).pow(2) + (hr_im - t_im).pow(2) + 1e-10).sum(dim=-1)
        return -dist

    def score_all_tails(self, node_emb, head, rel):
        """Score all possible tails. Returns [B, N]."""
        B = head.size(0)
        N = node_emb.size(0)
        d = self.dim

        h_re, h_im = self._get_complex(node_emb[head])   # [B, d]
        r_re, r_im = self._get_complex(self.rel_emb[rel])  # [B, d]

        # h ◦ r: [B, d]
        hr_re = h_re * r_re - h_im * r_im
        hr_im = h_re * r_im + h_im * r_re

        t_re = node_emb[:, :d]   # [N, d]
        t_im = node_emb[:, d:]   # [N, d]

        # ||hr - t|| for all t: expand to [B, N, d]
        d_re = hr_re.unsqueeze(1) - t_re.unsqueeze(0)  # [B, N, d]
        d_im = hr_im.unsqueeze(1) - t_im.unsqueeze(0)  # [B, N, d]

        dist = torch.sqrt(d_re.pow(2) + d_im.pow(2) + 1e-10).sum(dim=-1)  # [B, N]
        return -dist


def apply_inverse_param_sharing(decoder, data):
    """Bind IS_INVERSE relation parameters: w_{r_inv} = conj(w_r).

    For ComplEx: w_{r_inv} = conj(w_r) — real part unchanged, imaginary part negated.
      Proof: score(t, r_inv, h) = Re(⟨e_t, conj(w_r), ē_h⟩)
             = Re(conj(⟨e_h, w_r, ē_t⟩)) = score(h, r, t)  ✓

    For RotatE: phase_{r_inv} = -phase_r (equivalent to 2π - phase_r).
      Proof: r ◦ conj(r) = (cos²θ+sin²θ, -cosθsinθ+sinθcosθ) = (1, 0) = identity  ✓
      (Using -r = phase+π would give r∘(-r) = (-cos2θ, -sin2θ) ≠ identity for general θ.)

    This eliminates independent parameters for inverse relations,
    replacing the V6 L_inv soft constraint with an exact mathematical binding.
    """
    if not data.inverse_rel_pairs:
        return

    for r1_name, r2_name in data.inverse_rel_pairs:
        if r1_name not in data.rel_name_to_idx or r2_name not in data.rel_name_to_idx:
            continue
        r1_idx = data.rel_name_to_idx[r1_name]
        r2_idx = data.rel_name_to_idx[r2_name]

        if hasattr(decoder, 'rel_phase'):
            # RotatE: negate phase (equivalent to complex conjugate)
            with torch.no_grad():
                decoder.rel_phase[r2_idx] = -decoder.rel_phase[r1_idx]
            _register_inverse_hook(decoder.rel_phase, r1_idx, r2_idx,
                                    lambda x: -x)
        else:
            # ComplEx: complex conjugate (negate imaginary part only)
            d = decoder.dim
            with torch.no_grad():
                decoder.rel_emb[r2_idx] = torch.cat([
                    decoder.rel_emb[r1_idx, :d],
                    -decoder.rel_emb[r1_idx, d:]
                ])
            _register_inverse_hook(decoder.rel_emb, r1_idx, r2_idx,
                                    lambda x: torch.cat([x[:d], -x[d:]]))

    n_pairs = len(data.inverse_rel_pairs)
    print(f"IS_INVERSE param sharing applied to {n_pairs} relation pairs")


def _register_inverse_hook(param_tensor, src_idx, tgt_idx, transform_fn):
    """Register a hook that keeps tgt = transform_fn(src) after each backward step."""
    def hook(grad):
        # After gradient update, enforce the constraint
        with torch.no_grad():
            param_tensor[tgt_idx] = transform_fn(param_tensor[src_idx])
        return grad

    param_tensor.register_post_accumulate_grad_hook(hook)
    # Also initialize immediately
    with torch.no_grad():
        param_tensor[tgt_idx] = transform_fn(param_tensor[src_idx])
