# 对应文章:3.1 小节「在云服务器上跑 3 步看看」。
# 来源:原始脚本 step3.py,和文章代码块只差开头的说明和 import math。
# 运行:在 1.6-gpt-from-scratch 目录下先 bash get_data.sh,再 PYTHONPATH=. python demos/sec3_1_three_steps.py
"""在云服务器 CPU 上用很小的配置跑 3 步,看损失和一个参数怎么变。循环写法和 train.py 相同。"""
import torch, math
from data_clean import *
from gpt_clean import GPT
torch.manual_seed(1337)
B, T = 8, 32
model = GPT(len(chars), T=T, d=64, n_layer=2, n_head=4, p=0.0)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.99), weight_decay=0.1)
print("参数", sum(p.numel() for p in model.parameters()))
w = model.blocks[0].mlp[0].weight            # 盯住第 1 个块前馈层第一个矩阵的前 3 个数
print("第0步前 参数前3个", [round(v, 6) for v in w[0, :3].tolist()])
for s in range(3):
    x, y = get_batch("train", B, T)
    loss = model(x, y)[1]
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    g = w.grad[0, :3].tolist()
    opt.step()
    print(f"步 {s}  损失 {loss.item():.4f}  裁剪前梯度总长度 {norm.item():.4f}  裁剪后梯度前3个 {[round(v, 6) for v in g]}  更新后参数前3个 {[round(v, 6) for v in w[0, :3].tolist()]}")
