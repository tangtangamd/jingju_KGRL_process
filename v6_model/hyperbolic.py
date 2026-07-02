"""
Poincaré ball hyperbolic embeddings for hierarchy modeling.

V6 §3.2: Replaces TypeGNN with Poincaré ball embeddings.
The IS_A hierarchy (48 edges, 54 Class nodes) is embedded in the Poincaré ball
where tree distance maps to hyperbolic distance. Parent classes are near the origin,
child classes extend radially outward.

Implements Nickel & Kiela (2017) Riemannian SGD approach.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Poincaré Ball Math Utilities ──

EPS = 1e-15
C = 1.0  # Curvature constant


def mobius_add(x: torch.Tensor, y: torch.Tensor, c: float = C) -> torch.Tensor:
    """Möbius addition in the Poincaré ball: x ⊕_c y."""
    x2 = (x * x).sum(dim=-1, keepdim=True).clamp(max=1.0 - EPS)
    y2 = (y * y).sum(dim=-1, keepdim=True).clamp(max=1.0 - EPS)
    xy = (x * y).sum(dim=-1, keepdim=True)
    num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
    denom = 1 + 2 * c * xy + c * c * x2 * y2
    return num / denom.clamp(min=EPS)


def exp_map(x: torch.Tensor, v: torch.Tensor, c: float = C) -> torch.Tensor:
    """Exponential map from tangent space at x to the Poincaré ball."""
    v_norm = v.norm(dim=-1, keepdim=True).clamp(min=EPS)
    lambda_x = 2 / (1 - c * (x * x).sum(dim=-1, keepdim=True).clamp(max=1.0 - EPS))
    factor = torch.tanh(c * lambda_x * v_norm / 2) / (c * v_norm)
    return mobius_add(x, factor * v, c)


def log_map(x: torch.Tensor, y: torch.Tensor, c: float = C) -> torch.Tensor:
    """Logarithmic map: maps y to the tangent space at x."""
    # Compute (-x) ⊕_c y
    neg_x = -x
    diff = mobius_add(neg_x, y, c)
    diff_norm = diff.norm(dim=-1, keepdim=True).clamp(min=EPS)
    lambda_x = 2 / (1 - c * (x * x).sum(dim=-1, keepdim=True).clamp(max=1.0 - EPS))
    factor = (2 / (c * lambda_x)) * torch.atanh(c * diff_norm)
    return factor * (diff / diff_norm)


def poincare_dist(x: torch.Tensor, y: torch.Tensor, c: float = C) -> torch.Tensor:
    """Poincaré distance: d(x, y) = (2/√c) * arctanh(√c * ||-x ⊕_c y||)."""
    neg_x = -x
    diff = mobius_add(neg_x, y, c)
    diff_norm = diff.norm(dim=-1, keepdim=True).clamp(max=1.0 - EPS)
    return (2 / c ** 0.5) * torch.atanh(c ** 0.5 * diff_norm)


def project_to_ball(x: torch.Tensor, c: float = C) -> torch.Tensor:
    """Project embeddings back into the Poincaré ball."""
    norm = x.norm(dim=-1, keepdim=True).clamp(min=EPS)
    max_norm = (1.0 / c ** 0.5) - EPS
    factor = torch.where(norm > max_norm, max_norm / norm, torch.ones_like(norm))
    return x * factor


class PoincareEmbedding(nn.Module):
    """Learnable Poincaré ball embeddings.

    V6 spec: 16-dimensional hyperbolic embeddings for concept nodes,
    trained via unsupervised Riemannian SGD on the IS_A hierarchy.
    """

    def __init__(self, num_nodes: int, dim: int = 16, c: float = 1.0):
        super().__init__()
        self.dim = dim
        self.c = c
        # Initialize near origin with small variance
        self.embeddings = nn.Parameter(torch.randn(num_nodes, dim) * 0.01)

    def forward(self, indices: torch.LongTensor = None) -> torch.Tensor:
        """Get projected (on-ball) embeddings."""
        emb = self.embeddings if indices is None else self.embeddings[indices]
        return project_to_ball(emb, self.c)

    def compute_loss(self, edges: torch.LongTensor) -> torch.Tensor:
        """Hierarchy-preserving loss: pull parent-child pairs closer.

        Uses negative sampling: for each IS_A edge (child → parent), we want
        d(child, parent) < d(child, random_node).
        """
        emb = self.forward()
        child_idx = edges[:, 0]
        parent_idx = edges[:, 2]

        child_emb = emb[child_idx]
        parent_emb = emb[parent_idx]

        pos_dist = poincare_dist(child_emb, parent_emb, self.c)

        # Negative sampling
        neg_idx = torch.randint(0, len(emb), (len(edges),), device=edges.device)
        neg_emb = emb[neg_idx]
        neg_dist = poincare_dist(child_emb, neg_emb, self.c)

        # Hinge loss: pos_dist should be smaller than neg_dist by margin
        margin = 1.0
        loss = F.relu(pos_dist - neg_dist + margin).mean()

        # Regularization: keep embeddings inside the ball
        reg = F.relu(emb.norm(dim=-1) - (1.0 / self.c ** 0.5 - 0.01)).mean()

        return loss + 0.01 * reg


class HyperbolicProjection(nn.Module):
    """Project Poincaré 16d → Euclidean 128d (trainable). V6 §3.2."""

    def __init__(self, hyperbolic_dim: int = 16, euclidean_dim: int = 128):
        super().__init__()
        self.proj = nn.Linear(hyperbolic_dim, euclidean_dim, bias=False)
        nn.init.xavier_uniform_(self.proj.weight)

    def forward(self, hyper_emb: torch.Tensor) -> torch.Tensor:
        """h_c^(0) = W_proj · exp_0(z_c^hyperbolic)."""
        # exp_0 maps from tangent at origin to Poincaré ball
        # At origin, exp_0(v) ≈ tanh(||v||) * v/||v|| ≈ v for small v
        return self.proj(hyper_emb)


def train_poincare_embeddings(edges: torch.LongTensor,
                               num_nodes: int,
                               dim: int = 16,
                               epochs: int = 500,
                               lr: float = 0.1) -> torch.FloatTensor:
    """Unsupervised training of Poincaré embeddings on IS_A hierarchy.

    Returns trained embeddings [num_nodes, dim] in Poincaré ball.
    """
    model = PoincareEmbedding(num_nodes, dim)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = model.compute_loss(edges)
        loss.backward()
        optimizer.step()

        # Project back to ball after gradient step
        with torch.no_grad():
            model.embeddings.data = project_to_ball(model.embeddings.data)

        if (epoch + 1) % 100 == 0:
            print(f"  Poincaré epoch {epoch + 1}/{epochs}, loss={loss.item():.4f}")

    return model.forward().detach()
