# 对应文章:3.2 小节(GPU 利用率、显存读取量的手算)。
# 来源:写文章时的原始脚本;耗时数字抄自 colab_bench.out(m3_bench.py 在 T4 上的输出)。
# 运行:python m3_util.py
# 输入:无。几秒。
N, E, K = 16384, 8, 2
ms = {128: (0.56, 3.54), 512: (2.76, 9.03), 1024: (14.97, 28.35), 2048: (46.46, 104.40)}
print("GPU 每秒实际做了多少万亿次运算(T4 标称 65)")
for d, (t_small, t_moe) in ms.items():
    flop = 2 * N * 2 * d * 4 * d              # 两次矩阵乘,每个乘加算 2 次
    print(f"d={d:5d} 小稠密 {flop/t_small/1e9:5.1f}  MoE {K*flop/t_moe/1e9:5.1f}")
print("一层 MoE 的专家权重有多大(float16,每个数 2 字节)")
for d in (128, 2048):
    b = E * 2 * d * 4 * d * 2
    print(f"d={d:5d} {b/1e6:7.1f} MB  按 320 GB/s 读一遍 {b/320e9*1000:.3f} ms")
print("路由均匀随机时,一批 n 个 token 里某个专家一个都没分到的概率")
for n in (1, 4, 16, 64):
    print(f"n={n:3d} {(1 - K/E) ** n:.4f}  平均用到 {E*(1-(1-K/E)**n):.1f} 个专家")
