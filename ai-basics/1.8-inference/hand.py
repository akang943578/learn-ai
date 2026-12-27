# 对应文章:第二节 2.1 小节,贪心、top-p、重复惩罚的手算例子。
# 来源:写文章时的原始脚本,原样。
# 运行:在 ai-basics/1.8-inference 下 python hand.py
# 输入:无;几毫秒。
import math
names = list("abcde")
s = [3, 2, 1, 0.5, -1]          # 手工设的分数,和 1.6 第 5.4 节的 top-k 例子相同
def softmax(v):
    e = [math.exp(x) for x in v]; z = sum(e); return e, z, [x / z for x in e]
e, z, p = softmax(s)
print("e^s", [round(x, 3) for x in e], "和", round(z, 3))
print("概率", [f"{x:.1%}" for x in p])
print("贪心选", names[max(range(5), key=lambda i: s[i])])
cum = 0
for n, x in zip(names, p):
    print("top-p 累加", n, f"前面已有 {cum:.1%}", f"加上后 {cum+x:.1%}"); cum += x
for P in (0.9, 0.5):
    keep, c = [], 0
    for i in range(5):
        if c >= P: break
        keep.append(i); c += p[i]
    zz = sum(e[i] for i in keep)
    print(f"top-p {P}: 保留 {[names[i] for i in keep]} 原概率和 {c:.1%} 新概率", [f"{e[i]/zz:.1%}" for i in keep], "分母", round(zz, 3))
for pen in (1.3, 1.6):
    s2 = [x / pen if (n in "ae" and x > 0) else (x * pen if n in "ae" else x) for n, x in zip(names, s)]
    e2, z2, p2 = softmax(s2)
    print(f"重复惩罚 {pen}(a、e 出现过): 分数", [round(x, 3) for x in s2], "e^", [round(x, 3) for x in e2], "和", round(z2, 3),
          "概率", [f"{x:.1%}" for x in p2], "贪心选", names[max(range(5), key=lambda i: s2[i])])
# decode 粗算
N = 124439808; B = 320e9; F = 65e12
print("GPT-2 FP16 权重字节", N * 2, "读一遍(毫秒)", N * 2 / B * 1e3, "2N FLOPs", 2 * N, "峰值算完(毫秒)", 2 * N / F * 1e3, "倍数", (N * 2 / B) / (2 * N / F))
for L in (1, 1000):
    print(f"一次前向 {L} 个 token: 读权重 {N*2/B*1e3:.3f} ms, 计算 {2*N*L/F*1e3:.4f} ms")
print("T4 每读 1 字节要做多少 FLOP 才不闲着", F / B)
N16 = 10770816
print("1.6 模型 FP16 字节", N16 * 2, "读一遍(毫秒)", N16 * 2 / B * 1e3)
