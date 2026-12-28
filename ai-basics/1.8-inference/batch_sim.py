# 对应文章:第六节 6.1 小节,静态批处理和连续批处理的空闲格子模拟。
# 来源:写文章时新写的脚本,不加载模型,只数格子。
# 运行:在 ai-basics/1.8-inference 下 python batch_sim.py
# 输入:numpy;不到 1 秒。
import numpy as np

def static(lens, slots):
    # 每批 slots 个请求,整批等最长的写完才换下一批
    steps = used = 0
    for i in range(0, len(lens), slots):
        b = lens[i:i + slots]
        steps += max(b)
        used += sum(b)
    return steps, used

def continuous(lens, slots):
    # 每一步结束后,写完的请求立刻让出位置给队列里下一个
    queue, run, steps, used = list(lens), [], 0, 0
    while queue or run:
        while queue and len(run) < slots:
            run.append(queue.pop(0))
        steps += 1
        used += len(run)
        run = [r - 1 for r in run if r > 1]
    return steps, used

def show(name, lens, slots):
    for kind, f in (("静态", static), ("连续", continuous)):
        s, u = f(lens, slots)
        idle = s * slots - u
        print(f"{name} {kind}: 步数 {s}, 有效 {u}, 空闲 {idle}"
              f" ({idle / (s * slots):.1%})")

show("4 个请求 2 个位置", [3, 8, 2, 5], 2)
show("4 个请求 4 个位置", [3, 8, 2, 5], 4)
show("8 个请求", [3, 8, 2, 5, 6, 2, 4, 3], 4)
rng = np.random.default_rng(0)
lens = list(rng.integers(1, 201, size=1000))
show("1000 个请求", lens, 8)
