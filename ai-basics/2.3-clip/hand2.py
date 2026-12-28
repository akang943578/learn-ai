# 对应文章:2.3 第二节 2.2(T=1 时每行、每列的 e 的次方、总和、概率、−ln,逐步手算核对)。
# 来源:写文章时的原始脚本。
# 运行:python hand2.py > hand2.out(几毫秒)。
# 输入:无,相似度是手设的 3×3 表。
import math
S = [[0.8, 0.3, 0.1], [0.4, 0.7, 0.2], [0.1, 0.2, 0.9]]
for name, M in [("row", S), ("col", [list(c) for c in zip(*S)])]:
    tot = 0
    for i, r in enumerate(M):
        e = [math.exp(v) for v in r]; s = sum(e); p = e[i] / s
        tot += -math.log(p)
        print(name, i, [round(v, 3) for v in e], round(s, 3),
              round(p, 3), round(-math.log(p), 3))
    print(name, "mean", round(tot / 3, 3))
# 温度对第 1 行的影响
for T in [1, 0.5, 0.1, 0.07, 0.01]:
    e = [math.exp(v / T) for v in S[0]]; s = sum(e)
    print("T", T, "logits", [round(v / T, 2) for v in S[0]],
          "p", [round(v / s, 3) for v in e])
# 随机猜的损失
for n in [3, 8, 64, 32768]: print("ln", n, round(math.log(n), 3))
