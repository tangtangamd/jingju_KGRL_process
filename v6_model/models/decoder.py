"""
Decoders: ComplEx (main) + DistMult (baseline).

V6 §2.6: ComplEx main, DistMult control.
ComplEx uses complex-valued embeddings (d→2d real representation).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ComplEx(nn.Module):
    """ComplEx scoring function for link prediction.

    Score(h, r, t) = Re(⟨e_h, w_r, e_t⟩)
    = Re(e_h) ⊙ Re(w_r) ⊙ Re(e_t)
    + Re(e_h) ⊙ Im(w_r) ⊙ Im(e_t)
    + Im(e_h) ⊙ Re(w_r) ⊙ Im(e_t)
    - Im(e_h) ⊙ Im(w_r) ⊙ Re(e_t)
    """

    def __init__(self, num_relations: int, dim: int):
        super().__init__()
        self.dim = dim  # Real dimension (complex is dim*2 internally)
        # Complex relation embeddings: first half=real, second half=imag
        self.rel_emb = nn.Parameter(torch.FloatTensor(num_relations, dim * 2))
        nn.init.xavier_uniform_(self.rel_emb)

    def forward(self,
                node_emb: torch.Tensor,       # [N, d*2] — complex (first half real, second half imag)
                head: torch.LongTensor,       # [B]
                rel: torch.LongTensor,        # [B]
                tail: torch.LongTensor) -> torch.Tensor:
        """Score triples (h, r, t). Returns [B]."""
        d = self.dim

        h = node_emb[head]   # [B, d*2]
        t = node_emb[tail]   # [B, d*2]
        r = self.rel_emb[rel]  # [B, d*2]

        h_re, h_im = h[:, :d], h[:, d:]
        t_re, t_im = t[:, :d], t[:, d:]
        r_re, r_im = r[:, :d], r[:, d:]

        # ComplEx bilinear product
        score = (h_re * r_re * t_re).sum(dim=-1) \
              + (h_re * r_im * t_im).sum(dim=-1) \
              + (h_im * r_re * t_im).sum(dim=-1) \
              - (h_im * r_im * t_re).sum(dim=-1)

        return score

    def score_all_tails(self,
                        node_emb: torch.Tensor,  # [N, d*2]
                        head: torch.LongTensor,   # [B]
                        rel: torch.LongTensor) -> torch.Tensor:
        """Score all possible tails for each (h, r) pair. Returns [B, N]."""
        d = self.dim
        B = head.size(0)
        N = node_emb.size(0)

        h = node_emb[head]  # [B, d*2]
        r = self.rel_emb[rel]  # [B, d*2]

        h_re, h_im = h[:, :d], h[:, d:]  # [B, d]
        r_re, r_im = r[:, :d], r[:, d:]  # [B, d]
        t_re = node_emb[:, :d]   # [N, d]
        t_im = node_emb[:, d:]   # [N, d]

        # Re(⟨h, r, t⟩) — vectorized over all tails
        score = torch.mm(h_re * r_re, t_re.t()) \
              + torch.mm(h_re * r_im, t_im.t()) \
              + torch.mm(h_im * r_re, t_im.t()) \
              - torch.mm(h_im * r_im, t_re.t())

        return score  # [B, N]


class DistMult(nn.Module):
    """DistMult scoring function (baseline). Score(h, r, t) = Σ h_i * r_i * t_i."""

    def __init__(self, num_relations: int, dim: int):
        super().__init__()
        self.dim = dim
        self.rel_emb = nn.Parameter(torch.FloatTensor(num_relations, dim))
        nn.init.xavier_uniform_(self.rel_emb)

    def forward(self,
                node_emb: torch.Tensor,   # [N, d]
                head: torch.LongTensor,   # [B]
                rel: torch.LongTensor,    # [B]
                tail: torch.LongTensor) -> torch.Tensor:
        h = node_emb[head]
        t = node_emb[tail]
        r = self.rel_emb[rel]
        return (h * r * t).sum(dim=-1)

    def score_all_tails(self,
                        node_emb: torch.Tensor,  # [N, d]
                        head: torch.LongTensor,   # [B]
                        rel: torch.LongTensor) -> torch.Tensor:
        h = node_emb[head]  # [B, d]
        r = self.rel_emb[rel]  # [B, d]
        return torch.mm(h * r, node_emb.t())  # [B, N]
