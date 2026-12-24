import torch
import torch.nn as nn
import torch.nn.functional as F
# Mamba State Space Model Implementation
"""
Forms derived directly from ctrl theory, however discretized

Hidden state h'(t) = Ah(t) + bu(t)
Output y(t) = Ch(t) + Du(t)

Discretization formulas implemented below
"""
from dataclasses import dataClass
import math

@dataclass
class MambaConfig:
    d_model: int = 512
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    n_layers: int = 24
    vocab_size: int = 32000

    @property
    def d_inner(self):
        return self.expand * self.d_model

    @property
    def dt_rank(self):
        return math.ceil(self.d_model / 16)

# Mamba 1

def selective_scan(x, dt, A, B, C, D, state=None):
    """
    Shape info:
    x, dt: [batch, length, inner]
    A: [inner, state_dim]
    B, C: [batch, length, state_dim]
    D: [inner]
    state: [batch, inner, state_dim]
    """
    batch, length, inner = x.shape
    n = A.shape[-1]

    if state is None:
        state = x.new_zeros(batch, inner, n, dtype=torch.float32)

    outputs = []

    for t in range(length):
        u = x[:, t].float()
        delta = dt[:, t].float()

        dA = torch.exp(delta[..., None] * A)

        dBx = torch.einsum(
            "bd,bn->bdn", # outer product produces the n dimension (new)
            delta * u,
            B[:, t].float()
        )

        state = dA * state + dBx # state space inference

        y = torch.einsum(
            "bdn,bn->bd", # contracts away the n dimension
            state,
            C[:, t].float()
        )

        outputs.append(y + D * u)

    return torch.stack(outputs, dim=1).to(x.dtype), state

class MambaMixer:
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_inner
        n = cfg.d_state
        r = cfg.dt_rank
        
        self.n = n
        self.r = r

        self.in_proj = nn.Linear(
            cfg.d_model, 2*d, bias=False
        )

        self.conv = nn.Conv1d(
            d, d,
            kernel_size=cfg.d_conv
            groups=d,
            padding=cfg.d_conv-1
        )

        self.x_proj = nn.Linear(
            d, r + 2 * n, bias=False
        )
        
        self.dt_proj = nn.Linear(r, d)

        A = torch.arange(1, n+1).float()

        self.A_log = nn.Parameter(
            A.log().repeat(d, 1) # log state space representation learned and duplicated across d
        )

        self.D = nn.Parameter(torch.ones(d)) # skip connection matrix

        # output projection after all of A, B, C, and D
        self.out_proj = nn.Linear(
            d, cfg.d_model, bias=False
        )

    def forward(self, x, cache=None):
        length = x.size(1)

        u, z = self.in_proj(x).chunk(2, dim=-1) # splits last dimension in 2

        u = self.conv(u.transpose(1, 2))
        u = F.silu(u[..., :length].transpose(1, 2))

        dt, B, C = self.x_proj(u).split(
            [self.r, self.n, self.n], dim=-1 # similar to attn q, k, v splitting out
        )

        dt = F.softplus(self.dt_proj(dt)) # softplus is ReLU smooth, i.e. continuous gradient
        A = -self.A_log.float().exp()

        y, _ = selective_scan(
            u, dt, A, B, C, self.D.float()
        )

        return self.out_proj(y * F.silu(z))

class MambaBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        
        self.norm = nn.RMSNorm(cfg.d_model)

        self.mixer = MambaMixer(cfg)

    def forward(self, x):
        return x + self.mixer(self.norm(x))

