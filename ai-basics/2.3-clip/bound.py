# 对应文章:2.3 第二节 2.3(仅从余弦范围推出单行损失下界;整批不一定能取到)。
# 来源:合稿时补写的验算脚本,只用 math,几毫秒跑完。
# 运行:python bound.py > bound.out
# 输入:无;假设配对相似度 1、其余 N-1 个都是 -1,算正确答案的最大概率和损失下限。
import math
for T in (1, 0.07):
    for N in (3, 32, 32768):
        # 分数先除以温度:配对 1/T,错配 -1/T
        p = 1 / (1 + (N - 1) * math.exp(-2 / T))
        loss_bound = math.log1p((N - 1) * math.exp(-2 / T))
        print(f"T={T:g} N={N} p_upper_bound={p:.4f} loss_lower_bound={loss_bound:.5g}")
