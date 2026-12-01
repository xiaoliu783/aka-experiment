import time, torch, statistics
import torch._inductor.config as icfg

def time_events(fn, warmup=10, iters=50):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    ts=[]
    for _ in range(iters):
        s=torch.cuda.Event(True); e=torch.cuda.Event(True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)*1000  # us

# ---- rmsnorm ----
R_, H = 256, 4096
gy = torch.randn(R_,1,H, device="cuda", dtype=torch.bfloat16)
xn = torch.randn(R_,1,H, device="cuda", dtype=torch.bfloat16)
rstd = torch.rand(R_,1,1, device="cuda", dtype=torch.bfloat16).abs()+0.1
w = torch.randn(H, device="cuda", dtype=torch.bfloat16)
def rms_impl(gy, xn, rstd, norm_weight):
    gyf, xnf, rstdf, wf = (t.float() for t in (gy, xn, rstd, norm_weight))
    gyw = gyf * wf
    dgrad = rstdf * (gyw - xnf * (xnf * gyw).mean(-1, keepdim=True))
    wgrad = (xnf * gyf).sum(dim=(0, 1))
    return dgrad.to(gy.dtype), wgrad.to(gy.dtype)

# ---- swiglu ----
F_ = 3584
gy2 = torch.randn(R_,1,F_, device="cuda", dtype=torch.bfloat16)
gate = torch.randn(R_,1,F_, device="cuda", dtype=torch.bfloat16)
up = torch.randn(R_,1,F_, device="cuda", dtype=torch.bfloat16)
def sw_impl(gy, gate, up):
    gyf, g, u = (t.float() for t in (gy, gate, up))
    s = torch.sigmoid(g)
    return torch.cat([gyf*u*s*(1+g*(1-s)), gyf*g*s], dim=-1).to(gy.dtype)

def variant(impl, args, mode, coord):
    icfg.coordinate_descent_tuning = coord
    c = torch.compile(impl, mode=mode) if mode else torch.compile(impl)
    f = lambda: c(*args)
    t = time_events(f)
    icfg.coordinate_descent_tuning = False
    return t

for name, impl, args in [("rmsnorm", rms_impl, (gy,xn,rstd,w)), ("swiglu", sw_impl, (gy2,gate,up))]:
    r = {}
    r["default"] = variant(impl, args, None, False)
    r["default+cd"] = variant(impl, args, None, True)
    r["maxAT"] = variant(impl, args, "max-autotune-no-cudagraphs", False)
    r["maxAT+cd"] = variant(impl, args, "max-autotune-no-cudagraphs", True)
    print(name, {k: f"{v:.1f}us" for k,v in r.items()})
