# 对应文章:6.2 小节「怎么测、测了什么」,云服务器 CPU 上实测正式模型一步训练的耗时。
# 来源:原始脚本 cpu_step.py,原样。
# 运行:在 1.6-gpt-from-scratch 目录下先 bash get_data.sh,再 PYTHONPATH=. python demos/sec6_2_cpu_step.py
# 很慢:2 核 CPU 上约 3 分钟;用时和机器有关,损失值才能对上。另写 cpu_step.json(不提交)。
"""在云服务器 CPU 上用正式模型(10.8M 参数,T=256)实测训练一步的耗时。
B=64 在这台机器上内存不够(会用到交换分区),所以测 B=8 和 B=16,再按 B 线性推算 B=64。"""
import time, torch, json
from data_clean import *
from gpt_clean import GPT
torch.manual_seed(1337)
torch.set_num_threads(2)
T = 256
m = GPT(len(chars))
opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.99), weight_decay=0.1)
print("参数", sum(p.numel() for p in m.parameters()), "线程", torch.get_num_threads(), flush=True)
out = {}
for B in [8, 16]:
    ts = []
    for s in range(3):
        t0 = time.time()
        x, y = get_batch("train", B, T)
        loss = m(x, y)[1]
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        ts.append(time.time() - t0)
        print(f"B={B} 第 {s+1} 步 用时 {ts[-1]:.2f} 秒 损失 {loss.item():.4f}", flush=True)
    out[f"B{B}"] = ts
m.eval(); ctx = torch.tensor([encode("ROMEO:\n")])
t0 = time.time(); m.generate(ctx, 100, gen=torch.Generator().manual_seed(0)); g = time.time() - t0
print(f"生成 100 个字符 用时 {g:.2f} 秒", flush=True)
out["gen100_s"] = g
json.dump(out, open("cpu_step.json", "w"))
