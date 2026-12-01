import torch
from transformer_engine.pytorch import ixte_torch
R, H = 256, 4096
torch.manual_seed(0)
x = torch.randn(R, 1, H, device="cuda", dtype=torch.bfloat16)
w = (torch.randn(H, device="cuda", dtype=torch.bfloat16).abs() + 0.5)
eps = 1e-5
output, invvar = ixte_torch.rms_forward_affine(x, [H], w, eps)
xf = x.float()
var = xf.pow(2).mean(-1, keepdim=True)
rstd = torch.rsqrt(var + eps)
print("invvar shape/dtype:", tuple(invvar.shape), invvar.dtype)
print("invvar vs 1/(var+eps):", torch.allclose(invvar.float().view(R,1,1), 1/(var+eps), rtol=1e-2), (invvar.float().view(R,1,1) - 1/(var+eps)).abs().max().item())
print("invvar vs rstd:", torch.allclose(invvar.float().view(R,1,1), rstd, rtol=1e-2))
print("output vs xn*w:", torch.allclose(output.float(), (xf*rstd).to(torch.bfloat16).float()*w.float(), rtol=1e-2, atol=1e-2))
# backward: prod with raw x + mem_eff False vs output + True
gy = torch.randn(R, 1, H, device="cuda", dtype=torch.bfloat16)
gi_a, gw_a = ixte_torch.rms_backward_affine(gy, invvar, output, [H], w, False, None, eps, True)
gi_b, gw_b = ixte_torch.rms_backward_affine(gy, invvar, x, [H], w, False, None, eps, False)
print("mem_eff True vs False dgrad allclose:", torch.allclose(gi_a.float(), gi_b.float(), rtol=1e-2, atol=1e-2),
      "wgrad:", torch.allclose(gw_a.float(), gw_b.float(), rtol=1e-2, atol=1e-2))
# compiled-style from raw x + invvar(=1/(var+eps)): rstd=sqrt(invvar), xn=xf*rstd
rstd2 = invvar.float().view(R,1,1).sqrt()
print("sqrt(invvar) vs rstd:", (rstd2-rstd).abs().max().item())
