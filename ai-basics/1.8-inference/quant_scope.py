# 对应文章:第四节 4.3 小节,按张量、按通道、按组三种 scale 分法的手算例子。
# 来源:改写 1.8 时新增的脚本,原样。
# 运行:在 ai-basics/1.8-inference 下 python quant_scope.py
# 输入:无;几毫秒。
import torch

# 手设的 4×8 权重矩阵:行 = 输出通道,第 1 行第 5 列放一个离群值 8.0,其余在 ±0.5 内
W = torch.tensor([
    [0.12, -0.50, 0.33, 0.05, -0.27, 0.41, -0.08, 0.20],
    [-0.35, 0.07, 0.44, -0.15, 0.26, 8.00, -0.42, 0.18],
    [0.03, -0.21, 0.16, 0.38, -0.46, 0.09, 0.29, -0.12],
    [0.48, -0.06, -0.31, 0.22, 0.14, -0.39, 0.02, 0.25],
])
QMAX = 7  # int4 对称量化用 -7..7

def fq(block):
    # 一份数共用一个 scale:scale = 这份里最大的 |w| / 7
    s = block.abs().max() / QMAX
    return torch.round(block / s).clamp(-QMAX, QMAX) * s, s

def per_tensor(W):
    d, s = fq(W)
    return d, [s.item()]

def per_channel(W):
    out = [fq(r) for r in W]          # 每行(输出通道)一个 scale
    return torch.stack([d for d, _ in out]), [s.item() for _, s in out]

def per_group(W, g=4):
    ds, ss = [], []
    for r in W:                        # 每行再切成每 g 个数一组
        row = [fq(r[i:i + g]) for i in range(0, len(r), g)]
        ds.append(torch.cat([d for d, _ in row]))
        ss += [s.item() for _, s in row]
    return torch.stack(ds), ss

res = {}
for name, fn in [("按张量", per_tensor), ("按通道", per_channel),
                 ("按组 g=4", per_group)]:
    d, ss = fn(W)
    res[name] = d
    zero = ((d == 0) & (W != 0)).sum().item()
    err = (d - W).abs().mean().item()
    extra = len(ss) * 16 / W.numel()   # scale 按 16 位存,摊到每个权重
    print(f"== {name}: scale {len(ss)} 个, 变成 0 的 {zero} 个")
    print(f"   平均绝对误差 {err:.4f}, 每权重多 {extra:.2f} 位")
    for i in range(0, len(ss), 4):
        print("   scale", " ".join(f"{s:.4f}" for s in ss[i:i + 4]))

print("== 第 1 行(离群值所在的输出通道)逐个对照")
print(" 原值   按张量  按通道  按组")
for j in range(8):
    print(f"{W[1, j].item():+.2f}", *(f"{res[k][1, j].item():+.4f}"
          for k in res))
