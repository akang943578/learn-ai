# 对应文章:3.2 小节「AdamW 和 Adam + L2 差在哪」。
# 来源:原始脚本 wd.py,原样。
# 运行:python demos/sec3_2_weight_decay.py(不需要 input.txt)。另写 wd.json(作图用,不提交)。
"""Adam+L2 和 AdamW 的权重衰减对比。
手工设定:参数 w 从 1.0 出发;损失的梯度在 +G 和 -G 之间来回跳(平均为 0,相当于损失对 w 没有偏好),
只看权重衰减能把 w 拉小多少。G 取 1、0.1、0.01 三种。lr 1e-3、betas (0.9,0.99)、weight_decay 0.1 和 train.py 一样。"""
import torch, json
out = {}
def run(Opt, G, n=2000):
    w = torch.nn.Parameter(torch.tensor([1.0]))
    o = Opt([w], lr=1e-3, betas=(0.9, 0.99), weight_decay=0.1); hist = [1.0]
    for k in range(n):
        g = G if k % 2 == 0 else -G
        w.grad = torch.tensor([g]); o.step(); hist.append(w.item())
    return hist
for G in (1.0, 0.1, 0.01):
    a = run(torch.optim.Adam, G); b = run(torch.optim.AdamW, G)
    out[str(G)] = dict(adam_l2=a[::20], adamw=b[::20])
    print(f"G={G}: 2000 步后  Adam+L2 w={a[-1]:.4f}   AdamW w={b[-1]:.4f}")
json.dump(out, open("wd.json", "w"))
