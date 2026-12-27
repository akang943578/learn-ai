# 对应文章:第三节 3.5 小节,云服务器 CPU 上的测速。
# 来源:写文章时的原始脚本,原样;结果写进当前目录 bench_kv.json(写文章时的那份在 results/)。
# 运行:在 ai-basics/1.8-inference 下 PYTHONPATH=../1.6-gpt-from-scratch python bench_kv.py
# 输入:约 2 分钟。
# 测速:同一个随机初始化的模型(1.6 的配置),有缓存/没缓存各生成 n 个字符,每组 3 次取中位数
import time, statistics, json, torch
from gpt_kv import GPTKV

torch.set_num_threads(2)                         # 云服务器 2 核,固定用 2 个线程
torch.manual_seed(0)
m = GPTKV(65).eval()                             # 随机权重:速度只和形状有关,和权重好坏无关
start = torch.zeros(1, 1, dtype=torch.long)      # 开头 1 个字符(编号 0,换行),最多再写 255 个
print("torch", torch.__version__, "线程", torch.get_num_threads())

def run(fn, n):
    ts = []
    for r in range(3):
        g = torch.Generator().manual_seed(r)
        t0 = time.perf_counter(); out = fn(start, n, gen=g); ts.append(time.perf_counter() - t0)
        assert out.shape[1] == 1 + n
    return statistics.median(ts), ts

m.generate_kv(start, 10); m.generate(start, 10)  # 预热,不计时
res = []
for n in (50, 100, 200, 255):
    t_kv, a = run(m.generate_kv, n)
    t_pl, b = run(m.generate, n)
    res.append(dict(n=n, kv=t_kv, plain=t_pl, kv_all=a, plain_all=b))
    print(f"n={n:3d} 有缓存 {t_kv:7.2f} 秒 每字 {1000*t_kv/n:6.1f} 毫秒 | 没缓存 {t_pl:7.2f} 秒 每字 {1000*t_pl/n:6.1f} 毫秒 | 快 {t_pl/t_kv:5.1f} 倍", flush=True)
    print("   3 次原始(秒) 有缓存", [round(x, 2) for x in a], "没缓存", [round(x, 2) for x in b], flush=True)

# 每一步单独计时(n=255 那次,种子 0):看每个字符花的时间随位置怎么变
def per_step(use_kv):
    g = torch.Generator().manual_seed(0); idx = start; ts = []
    with torch.no_grad():
        if use_kv:
            lg, c = m.forward_kv(idx, [None] * 6)
        for _ in range(255):
            t0 = time.perf_counter()
            if use_kv:
                nxt = torch.multinomial(torch.softmax(lg[:, -1], -1), 1, generator=g)
                lg, c = m.forward_kv(nxt, c)
            else:
                lg, _ = m(idx)
                nxt = torch.multinomial(torch.softmax(lg[:, -1], -1), 1, generator=g)
            idx = torch.cat([idx, nxt], 1); ts.append(time.perf_counter() - t0)
    if use_kv:
        nb = sum(t.numel() * t.element_size() for kv in c for t in kv)
        print("生成完 256 个位置后,缓存一共", sum(t.numel() for kv in c for t in kv), "个数,",
              nb, "字节 =", round(nb / 2**20, 2), "MiB;每块 K 的形状", tuple(c[0][0].shape))
    return ts
pk, pp = per_step(True), per_step(False)
for i in (0, 49, 99, 199, 254):
    print(f"第 {i+1:3d} 个字符:有缓存 {1000*pk[i]:6.1f} 毫秒,没缓存 {1000*pp[i]:6.1f} 毫秒")
json.dump(dict(res=res, step_kv=pk, step_plain=pp), open("bench_kv.json", "w"))
