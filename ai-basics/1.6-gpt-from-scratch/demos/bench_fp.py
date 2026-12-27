# 对应文章:3.5 小节「快了多少」,在 T4 上比较 float32 和混合精度每步耗时。
# 来源:原始脚本 bench_fp.py,原样。
# 运行:只能在有 NVIDIA 显卡的机器上跑(写死了 cuda),在 1.6-gpt-from-scratch 目录下 PYTHONPATH=. python demos/bench_fp.py。另写 bench_fp.json。
"""同一个 10.8M 模型、同一批大小:比较 float32 和混合精度 float16 每步训练耗时。"""
import time, json, torch
from data_clean import *
from gpt_clean import GPT
dev = "cuda"; B, T = 64, 256; R = {}
for amp in (False, True):
    torch.manual_seed(0); m = GPT(len(chars)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    sc = torch.amp.GradScaler("cuda", enabled=amp)
    for k in range(23):
        if k == 3: torch.cuda.synchronize(); t = time.time()
        x, y = get_batch("train", B, T, dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=amp):
            loss = m(x, y)[1]
        opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.step(opt); sc.update()
    torch.cuda.synchronize()
    R["fp16" if amp else "fp32"] = dict(step_s=(time.time() - t) / 20, mem_gb=torch.cuda.max_memory_allocated() / 1e9)
    torch.cuda.reset_peak_memory_stats(); del m, opt
print(R); json.dump(R, open("bench_fp.json", "w"))
