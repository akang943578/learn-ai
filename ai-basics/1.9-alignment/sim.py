# 对应文章:第三节 3.3 小节「小模拟:只看谁赢谁,能学回真实分数吗」。
# 来源:写文章时的原始脚本,原样(文章 3.3 的代码块就是它)。
# 运行:在 ai-basics/1.9-alignment 下 python sim.py
# 输入:无,只用 numpy 和 torch,几秒。
import numpy as np, torch
rng = np.random.default_rng(0)
true = np.array([2.0, 1.0, 0.0, -0.5, -2.0])   # 手设的真实好坏分
N = 200
pairs = []
for _ in range(N):
    i, j = rng.choice(5, 2, replace=False)
    p = 1 / (1 + np.exp(-(true[i] - true[j])))  # i 被选中的概率
    if rng.random() < p: pairs.append((i, j))    # (chosen, rejected)
    else: pairs.append((j, i))
c = torch.tensor([a for a, b in pairs]); r = torch.tensor([b for a, b in pairs])
s = torch.zeros(5, requires_grad=True)
opt = torch.optim.SGD([s], lr=0.5)
for step in range(301):
    loss = -torch.nn.functional.logsigmoid(s[c] - s[r]).mean()
    if step % 50 == 0:
        v = " ".join(f"{x:+.2f}" for x in s.detach().numpy())
        print(f"step {step:3d} loss {loss.item():.4f} s {v}")
    opt.zero_grad(); loss.backward(); opt.step()
L = s.detach().numpy()
print("学到的分数之和", f"{L.sum():+.4f}")
l10 = -torch.nn.functional.logsigmoid((s[c] + 10) - (s[r] + 10)).mean()
print(f"原损失 {loss.item():.4f} 全部加10后 {l10.item():.4f}")
print("同序", list(np.argsort(-L)) == list(np.argsort(-true)))
