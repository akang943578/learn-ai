# 对应文章:2.7 小节(CPU 上稠密与 MoE 每步耗时)。
# 来源:写文章时的原始脚本,只加了文件头注释。
# 运行:在本目录下 python time_cpu.py
# 输入:无。约 3 分钟,内存留 3 GB 以上。
import time, torch
from moe import make_model
torch.manual_seed(0)
for kind in ("dense", "moe"):
    m = make_model(65, kind); opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randint(0, 65, (64, 64)); ts = []
    for i in range(25):
        t = time.time(); _, l = m(x, x); opt.zero_grad(); l.backward(); opt.step()
        ts.append(time.time() - t)
    print(kind, "ms/step", round(1000 * sorted(ts[5:])[10], 1))
