import math, time, torch
import torch.nn.functional as F
B, S, H, D = 1, 256, 8, 128
torch.manual_seed(0)
dt = torch.bfloat16
def mk(): return torch.randn(B*S, H, D, device="cuda", dtype=dt)
dout, q, k, v = mk(), mk(), mk(), mk()

def eager_math(dout, q, k, v):
    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)
    qt, kt, vt = (t.view(B,S,H,D).permute(0,2,1,3) for t in (q2,k2,v2))
    scores = qt @ kt.transpose(-1,-2) / math.sqrt(D)
    mask = torch.triu(torch.ones(S,S,device="cuda",dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    p = torch.softmax(scores.float(), dim=-1).to(dt)
    o = p @ vt
    o.backward(dout.view(B,S,H,D).permute(0,2,1,3))
    return q2.grad, k2.grad, v2.grad

def sdpa_bwd(dout, q, k, v):
    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)
    qt, kt, vt = (t.view(B,S,H,D).transpose(1,2) for t in (q2,k2,v2))
    o = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True)
    o.backward(dout.view(B,S,H,D).transpose(1,2))
    return q2.grad, k2.grad, v2.grad

# which backend does SDPA pick?
from torch.nn.attention import SDPBackend, sdpa_kernel
for be in [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]:
    try:
        with sdpa_kernel(be):
            qt, kt, vt = (t.view(B,S,H,D).transpose(1,2) for t in (q,k,v))
            o = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True)
            torch.cuda.synchronize()
            print(f"{be}: FORWARD OK")
    except Exception as e:
        print(f"{be}: FAIL {type(e).__name__} {str(e)[:120]}")

g_ref = eager_math(dout,q,k,v)
g_sdpa = sdpa_bwd(dout,q,k,v)
for i,(a,b) in enumerate(zip(g_ref,g_sdpa)):
    diff = (a.float()-b.float()).abs().max().item()
    rel = (diff / a.float().abs().clamp_min(1e-3).max()).item()
    print(f"grad{i}: max_abs_diff {diff:.4e} rel {rel:.2e} allclose {torch.allclose(a.float(),b.float(),atol=1e-2,rtol=1e-2)}")

def bench(f, iters=50):
    for _ in range(10): f()
    torch.cuda.synchronize(); t0=time.time()
    for _ in range(iters): f()
    torch.cuda.synchronize(); return (time.time()-t0)/iters*1e6
print(f"eager_math bwd: {bench(lambda: eager_math(dout,q,k,v)):.1f}us")
print(f"sdpa eager bwd: {bench(lambda: sdpa_bwd(dout,q,k,v)):.1f}us")
csdpa = torch.compile(lambda q,k,v,dout: None)  # placeholder
def _f(q,k,v):
    qt, kt, vt = (t.view(B,S,H,D).transpose(1,2) for t in (q,k,v))
    return F.scaled_dot_product_attention(qt, kt, vt, is_causal=True)
cf = torch.compile(_f)
def sdpa_compiled(dout,q,k,v):
    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)
    o = cf(q2,k2,v2)
    o.backward(dout.view(B,S,H,D).transpose(1,2))
    return q2.grad, k2.grad, v2.grad
sdpa_compiled(dout,q,k,v)
print(f"sdpa compiled bwd: {bench(lambda: sdpa_compiled(dout,q,k,v)):.1f}us")
