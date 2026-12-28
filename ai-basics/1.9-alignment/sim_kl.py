# 对应文章:第三节 3.4 小节「小模拟:扣不扣 KL」。
# 来源:写文章时的原始脚本,原样。
# 运行:在 ai-basics/1.9-alignment 下 python sim_kl.py
# 输入:无,只用 numpy;几秒跑完。
# 模型只从 3 个手设回答里选一个,奖励模型有漏洞,对比 β=0 和 β=0.5
import numpy as np

NAMES = ["简短正确", "啰嗦讨好", "答错"]
P_SFT = np.array([0.5, 0.3, 0.2])    # SFT 模型的分布,手设
R_RM = np.array([1.0, 1.5, -1.0])    # 奖励模型分,手设,偏爱啰嗦讨好
R_HUMAN = np.array([1.0, 0.2, -1.0])  # 人的真实分,手设
LR, STEPS = 0.5, 200

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def train(beta):
    z = np.log(P_SFT)                 # 起点:策略 = SFT
    hist = []
    for t in range(STEPS + 1):
        pi = softmax(z)
        ratio = np.log(pi / P_SFT)
        kl = (pi * ratio).sum()
        hist.append((pi.copy(), pi @ R_RM, pi @ R_HUMAN, kl))
        score = R_RM - beta * ratio   # 每个回答的得分 r - β·log 比值
        grad = pi * (score - pi @ score)  # 期望得分对 logits 的梯度
        z += LR * grad
    return hist

H = {}
for beta in [0.0, 0.5]:
    H[beta] = h = train(beta)
    print(f"β={beta}")
    for t in [0, 10, 50, 200]:
        pi, rm, hu, kl = h[t]
        p = " ".join(f"{x:.3f}" for x in pi)
        print(f" step{t:4d} p {p} RM {rm:.3f}"
              f" 人 {hu:.3f} KL {round(kl, 3) + 0:.3f}")
np.save("sim_kl_hist.npy", np.array(
    [[np.r_[pi, rm, hu, kl] for pi, rm, hu, kl in H[b]]
     for b in [0.0, 0.5]]))
