"""Readable PyTorch Mamba-1 recurrence for CPU shape/gradient verification.

Matches the original Mamba-1 parameter names and real-valued variable-B/C
recurrence used by this project. It is deliberately unfused and slower than
the upstream CUDA implementation. No inference-cache or Mamba-2 support.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class MambaReference(nn.Module):
    def __init__(self, d_model, d_state=8, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = expand * d_model
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv,
                                groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        nn.init.uniform_(self.dt_proj.weight, -self.dt_rank ** -.5, self.dt_rank ** -.5)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(.1) - math.log(.001)) + math.log(.001))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.dt_proj.bias._no_reinit = True
        self.A_log = nn.Parameter(torch.arange(1, d_state + 1, dtype=torch.float32).log().repeat(self.d_inner, 1))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.A_log._no_weight_decay = True
        self.D._no_weight_decay = True
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, hidden_states):
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.d_model:
            raise ValueError("Expected (batch, sequence, d_model)")
        batch, length, _ = hidden_states.shape
        x, z = self.in_proj(hidden_states).chunk(2, dim=-1)
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., :length]).transpose(1, 2)
        dt, b, c = torch.split(self.x_proj(x), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(F.linear(dt, self.dt_proj.weight).float() + self.dt_proj.bias.float())
        u = x.float()
        a = -self.A_log.float().exp()
        state = torch.zeros(batch, self.d_inner, self.d_state, dtype=torch.float32, device=x.device)
        outputs = []
        for t in range(length):
            state = (delta[:, t, :, None] * a[None]).exp() * state + delta[:, t, :, None] * b[:, t, None, :].float() * u[:, t, :, None]
            y = (state * c[:, t, None, :].float()).sum(-1) + self.D.float() * u[:, t]
            outputs.append(y * F.silu(z[:, t].float()))
        return self.out_proj(torch.stack(outputs, dim=1).to(hidden_states.dtype))


def make_mamba(backend, **kwargs):
    if backend == "reference":
        return MambaReference(**kwargs)
    if backend == "upstream":
        from mamba_ssm import Mamba
        return Mamba(**kwargs)
    raise ValueError("mamba_backend must be 'reference' or 'upstream'")

