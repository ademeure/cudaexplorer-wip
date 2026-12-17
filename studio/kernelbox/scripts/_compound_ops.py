"""Compound-op definitions shared by the precision sweeps.

``OPS`` maps an op name to
``{'fn': callable, 'make': lambda B, D, std, device='cuda': inputs}``.
``sweep_precision`` uses the whole table; ``sweep_backward`` and ``error_budget``
select the subset they need. Adding or fixing an op happens here once.
"""
import torch


def rmsnorm(x, w, eps=1e-5):
    return x * x.pow(2).mean(-1, keepdim=True).add(eps).rsqrt() * w

def gelu_rmsnorm(x, w, eps=1e-5):
    h = torch.nn.functional.gelu(x)
    return h * h.pow(2).mean(-1, keepdim=True).add(eps).rsqrt() * w

def layernorm(x, w, b, eps=1e-5):
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), w, b, eps)

def softmax(x):
    return torch.nn.functional.softmax(x, dim=-1)

def gelu(x):
    return torch.nn.functional.gelu(x)

def silu(x):
    return torch.nn.functional.silu(x)

def swiglu(x, w_gate, w_up):
    return torch.nn.functional.silu(x @ w_gate.T) * (x @ w_up.T)

def attention(q, k, v):
    scores = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
    attn = torch.nn.functional.softmax(scores, dim=-1)
    return attn @ v

def mlp(x, w1, w2):
    return torch.nn.functional.gelu(x @ w1.T) @ w2.T

def residual_ln(x, w_proj, w_ln, b_ln):
    h = x @ w_proj.T
    h = torch.nn.functional.layer_norm(h, (h.shape[-1],), w_ln, b_ln)
    return x + h

def cross_entropy(logits, targets):
    return torch.nn.functional.cross_entropy(logits, targets)

def adamw_step(param, grad, m, v, step, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.01):
    m_new = beta1 * m + (1 - beta1) * grad
    v_new = beta2 * v + (1 - beta2) * grad.pow(2)
    m_hat = m_new / (1 - beta1 ** step)
    v_hat = v_new / (1 - beta2 ** step)
    return param - lr * (m_hat / (v_hat.sqrt() + eps) + wd * param)


OPS = {
    'rmsnorm': {
        'fn': rmsnorm,
        'make': lambda B, D, std, device='cuda': (
            torch.randn(B, D, device=device) * std,
            torch.ones(D, device=device),
        ),
    },
    'gelu_rmsnorm': {
        'fn': gelu_rmsnorm,
        'make': lambda B, D, std, device='cuda': (
            torch.randn(B, D, device=device) * std,
            torch.ones(D, device=device),
        ),
    },
    'layernorm': {
        'fn': layernorm,
        'make': lambda B, D, std, device='cuda': (
            torch.randn(B, D, device=device) * std,
            torch.ones(D, device=device),
            torch.zeros(D, device=device),
        ),
    },
    'softmax': {
        'fn': softmax,
        'make': lambda B, D, std, device='cuda': (
            torch.randn(B, D, device=device) * std,),
    },
    'gelu': {
        'fn': gelu,
        'make': lambda B, D, std, device='cuda': (
            torch.randn(B, D, device=device) * std,),
    },
    'silu': {
        'fn': silu,
        'make': lambda B, D, std, device='cuda': (
            torch.randn(B, D, device=device) * std,),
    },
    'swiglu': {
        'fn': swiglu,
        'make': lambda B, D, std, device='cuda': (
            torch.randn(B, D, device=device) * std,
            torch.randn(D, D, device=device) * (D ** -0.5),
            torch.randn(D, D, device=device) * (D ** -0.5),
        ),
    },
    'attention': {
        'fn': attention,
        'make': lambda B, D, std, device='cuda': (
            torch.randn(B, 8, 64, D, device=device) * std,
            torch.randn(B, 8, 64, D, device=device) * std,
            torch.randn(B, 8, 64, D, device=device) * std,
        ),
    },
    'mlp': {
        'fn': mlp,
        'make': lambda B, D, std, device='cuda': (
            torch.randn(B, D, device=device) * std,
            torch.randn(4 * D, D, device=device) * (D ** -0.5),
            torch.randn(D, 4 * D, device=device) * ((4 * D) ** -0.5),
        ),
    },
    'residual_ln': {
        'fn': residual_ln,
        'make': lambda B, D, std, device='cuda': (
            torch.randn(B, D, device=device) * std,
            torch.randn(D, D, device=device) * (D ** -0.5),
            torch.ones(D, device=device),
            torch.zeros(D, device=device),
        ),
    },
    'cross_entropy': {
        'fn': cross_entropy,
        'make': lambda B, D, std, device='cuda': (
            torch.randn(B, D, device=device) * std,
            torch.randint(0, D, (B,), device=device),
        ),
    },
    'adamw_step': {
        'fn': adamw_step,
        'make': lambda B, D, std, device='cuda': (
            torch.randn(B, D, device=device) * std,          # param
            torch.randn(B, D, device=device) * std,          # grad
            torch.randn(B, D, device=device).abs() * 0.1,    # m
            torch.randn(B, D, device=device).abs() * 0.01,   # v
            10,                                                # step
        ),
    },
}
