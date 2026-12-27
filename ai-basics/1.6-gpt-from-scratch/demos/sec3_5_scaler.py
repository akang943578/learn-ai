# 对应文章:3.5 小节混合精度里 GradScaler 遇到 inf 梯度的实验,以及 3.2 小节 AdamW 默认参数。
# 来源:原始脚本 scaler.py,原样。
# 运行:python demos/sec3_5_scaler.py(不需要 input.txt)。
"""GradScaler 遇到 inf 梯度时怎么做;AdamW 的默认参数。"""
import torch, inspect
print("AdamW 默认", {k: v.default for k, v in inspect.signature(torch.optim.AdamW).parameters.items() if k in ("lr", "betas", "weight_decay")})
w = torch.nn.Parameter(torch.tensor([1.0])); o = torch.optim.SGD([w], lr=0.1)
sc = torch.amp.GradScaler("cpu")
for g in (float("inf"), 2.0):
    loss = (w * g).sum(); o.zero_grad(); sc.scale(loss).backward()
    sc.step(o); sc.update(); print(f"梯度 {g}: 更新后 w={w.item()}  新的放大倍数 {sc.get_scale()}")
