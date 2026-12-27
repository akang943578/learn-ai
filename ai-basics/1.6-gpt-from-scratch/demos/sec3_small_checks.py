# 对应文章:3.2 AdamW 一步手算、3.4 梯度裁剪 (3, 4) 的例子、3.5 float16 下溢与放大。
# 来源:原始脚本 small.py,原样。3.4 小节的代码块就是其中第 2) 段。
# 运行:python demos/sec3_small_checks.py(不需要 input.txt)。
"""AdamW 一步手算对账、Adam+L2 对比、梯度裁剪 (3,4)、float16 下溢与放大。"""
import torch
# 1) AdamW 一步:参数 w=1.0、梯度 g=0.5(手工设的数)
for name, Opt, wd in (("AdamW", torch.optim.AdamW, 0.1), ("Adam+L2", torch.optim.Adam, 0.1)):
    for g0 in (0.5, 0.005):
        w = torch.nn.Parameter(torch.tensor([1.0]))
        o = Opt([w], lr=1e-3, betas=(0.9, 0.99), weight_decay=wd)
        w.grad = torch.tensor([g0]); o.step()
        print(f"{name} 梯度 {g0}: 一步后 w = {w.item():.7f}  变化 {w.item() - 1:.7f}")
# 2) 梯度裁剪:两个参数,梯度 (3, 4)
a = torch.nn.Parameter(torch.zeros(1)); b = torch.nn.Parameter(torch.zeros(1))
a.grad = torch.tensor([3.0]); b.grad = torch.tensor([4.0])
n = torch.nn.utils.clip_grad_norm_([a, b], 1.0)
print("裁剪前总长度", n.item(), "裁剪后", a.grad.item(), b.grad.item())
a.grad = torch.tensor([0.3]); b.grad = torch.tensor([0.4])
n = torch.nn.utils.clip_grad_norm_([a, b], 1.0)
print("长度 0.5 时:裁剪前", n.item(), "裁剪后", a.grad.item(), b.grad.item())
# 3) float16
print("float16 最大", torch.finfo(torch.float16).max, "最小正常数", torch.finfo(torch.float16).tiny)
for v in (1e-3, 1e-5, 1e-7, 1e-8, 70000.0):
    print(f"{v:g} 存成 float16 ->", torch.tensor(v, dtype=torch.float16).item())
g = 1e-8
print("1e-8 先乘 65536 再存 float16 ->", torch.tensor(g * 65536, dtype=torch.float16).item(),
      " 再除回 ->", torch.tensor(g * 65536, dtype=torch.float16).float().item() / 65536)
print("GradScaler 默认初始放大倍数", torch.amp.GradScaler("cpu").get_scale() if hasattr(torch.amp.GradScaler("cpu"), "get_scale") else None)
