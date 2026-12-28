# 对应文章:第六节 6.3 小节,FlashAttention 的分块 softmax 和直接算结果一样。
# 来源:写文章时新写的脚本,只用 torch 小张量。
# 运行:在 ai-basics/1.8-inference 下 python online_softmax.py
# 输入:torch;不到 1 秒。
import torch

torch.manual_seed(0)
T, d = 4096, 128
print(f"分数表一层: {T}x{T}x32 头x2 字节 = "
      f"{T * T * 32 * 2:,} 字节")

# 1) 一行分数分两块:先各自求最大值和分母,再合并
s = torch.randn(8, dtype=torch.float64) * 3
a, b = s[:4], s[4:]
ma, mb = a.max(), b.max()
la, lb = torch.exp(a - ma).sum(), torch.exp(b - mb).sum()
m = torch.maximum(ma, mb)
l = la * torch.exp(ma - m) + lb * torch.exp(mb - m)
p = torch.exp(s - m) / l
print("8 个分数分两块, 和直接 softmax 最大差:",
      f"{(p - torch.softmax(s, 0)).abs().max().item():.1e}")

# 2) 整个注意力按 K、V 分块算,不存完整的 T x T 分数表
q = torch.randn(256, 64, dtype=torch.float64)
k = torch.randn(1024, 64, dtype=torch.float64)
v = torch.randn(1024, 64, dtype=torch.float64)
ref = torch.softmax(q @ k.T / 8, dim=-1) @ v      # 直接算
m = torch.full((256, 1), -float("inf"), dtype=torch.float64)
l = torch.zeros(256, 1, dtype=torch.float64)
o = torch.zeros(256, 64, dtype=torch.float64)
B = 128                                          # 每块 128 个位置
for j in range(0, 1024, B):
    sc = q @ k[j:j + B].T / 8                      # 只有 256 x 128
    m_new = torch.maximum(m, sc.max(-1, keepdim=True).values)
    fix = torch.exp(m - m_new)                     # 旧结果的修正系数
    pe = torch.exp(sc - m_new)
    l = l * fix + pe.sum(-1, keepdim=True)
    o = o * fix + pe @ v[j:j + B]
    m = m_new
out = o / l
print(f"分 {1024 // B} 块算注意力, 和直接算最大差:"
      f" {(out - ref).abs().max().item():.1e}")
print(f"直接算存的分数表: {256 * 1024:,} 个数;"
      f" 分块每次: {256 * B:,} 个")
