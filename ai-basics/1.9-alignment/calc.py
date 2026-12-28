# 对应文章:第三节 3.3 小节(Bradley-Terry 损失)、3.4 小节(KL)的手算表。
# 来源:写文章时的原始脚本,原样。
# 运行:在 ai-basics/1.9-alignment 下 python calc.py
# 输入:无。
# 手算表用的数:Bradley-Terry 损失,以及 3 个 token 的 KL
import math
for d in (-2, 0, 2):
    sg = 1 / (1 + math.exp(-d))
    print(f"分差 {d:+d} sigma {sg:.4f} 损失 {-math.log(sg):.4f}")
ref = [0.6, 0.3, 0.1]
for name, pi in (("温和", [0.7, 0.2, 0.1]), ("极端", [0.98, 0.01, 0.01])):
    terms = [p * math.log(p / q) for p, q in zip(pi, ref)]
    t = " ".join(f"{x:+.4f}" for x in terms)
    print(f"{name} 每项 {t} KL {sum(terms):.4f}")
