# 对应文章:第五节 5.4 小节,(m,768)@(768,3072) 矩阵乘法的耗时。
# 来源:写文章时的补充脚本,原样。
# 运行:在 ai-basics/1.8-inference 下 python mm_scan.py
# 输入:无;几秒。
# 补充:GPT-2 前馈层大小的一次矩阵乘法 (m,768)@(768,3072),m 行输入的耗时
import time, statistics, torch
torch.set_num_threads(2)
W = torch.randn(768, 3072)
for m in (1, 2, 4, 8, 16, 64):
    x = torch.randn(m, 768); ts = []
    for r in range(205):
        t = time.perf_counter(); x @ W
        if r >= 5: ts.append(time.perf_counter() - t)
    md = statistics.median(ts)
    print(f"m={m:2d}: {md*1e6:7.0f} 微秒, 读权重 {W.numel()*4/1e6:.1f} MB, 算 {2*m*768*3072/1e6:.1f} 百万次浮点运算(FLOPs)")
