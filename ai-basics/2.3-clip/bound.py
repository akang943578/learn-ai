# 对应文章:2.3 第二节 2.3(余弦只在 -1 到 1 之间时,对比损失最低能到多少)。
# 来源:合稿时补写的验算脚本,只用 math,几毫秒跑完。
# 运行:python bound.py > bound.out
# 输入:无;假设配对相似度 1、其余 N-1 个都是 -1,算正确答案的最大概率和损失下限。
import math
for T in (1, 0.07):
    for N in (3, 32, 32768):
        # 分数先除以温度:配对 1/T,错配 -1/T
        p = 1 / (1 + (N - 1) * math.exp(-2 / T))
        print(f"T={T:g} N={N} best_p={p:.4f} min_loss={-math.log(p):.4f}")
