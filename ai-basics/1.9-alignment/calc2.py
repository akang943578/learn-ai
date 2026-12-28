# 对应文章:第三节 3.4 小节「小模拟:扣不扣 KL」里手算第 1 步的表。
# 来源:写文章时的原始脚本,原样。
# 运行:在 ai-basics/1.9-alignment 下 python calc2.py
# 输入:无,只用 numpy。
import numpy as np
pi = np.array([0.5, 0.3, 0.2]); R = np.array([1.0, 1.5, -1.0])
m = pi @ R
g = pi * (R - m)
print(f"期望分 {m:.3f}")
print("比平均高", " ".join(f"{x:+.3f}" for x in R - m))
print("梯度", " ".join(f"{x:+.3f}" for x in g))
z = np.zeros(3) + np.log(pi) + 0.5 * g
p = np.exp(z) / np.exp(z).sum()
print("一步后 p", " ".join(f"{x:.3f}" for x in p))
