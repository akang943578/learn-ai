# 对应文章:2.3 第二节 2.2(对比损失对 3×3 相似度每一格的负梯度,看每格被往哪推)。
# 来源:写文章时的原始脚本。
# 运行:python grad.py > grad.out(几秒)。
# 输入:无,相似度是手设的 3×3 表,温度 1。
import torch, torch.nn.functional as F
S = torch.tensor([[0.8, 0.3, 0.1], [0.4, 0.7, 0.2],
                  [0.1, 0.2, 0.9]], requires_grad=True)
y = torch.arange(3)
loss = (F.cross_entropy(S, y) + F.cross_entropy(S.T, y)) / 2
loss.backward()
print("loss", round(loss.item(), 3))
for r in (-S.grad).tolist(): print([round(v, 3) for v in r])
