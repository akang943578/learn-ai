# 对应文章:2.3 第二节 2.3(3×3 相似度表在不同温度下的每行、每列概率和总损失)。
# 来源:写文章时的原始脚本。
# 运行:python hand.py > hand.out(几秒)。
# 输入:无,相似度是手设的 3×3 表。
import torch, torch.nn.functional as F
S = torch.tensor([[0.8, 0.3, 0.1],
                  [0.4, 0.7, 0.2],
                  [0.1, 0.2, 0.9]])
for T in [1.0, 0.5, 0.1, 0.07, 0.01]:
    L = S / T
    pr = F.softmax(L, dim=1)    # 每行:一张图挑一句话
    pc = F.softmax(L, dim=0)    # 每列:一句话挑一张图
    y = torch.arange(3)
    li = F.cross_entropy(L, y); lt = F.cross_entropy(L.T, y)
    print(f"T={T}")
    print(" row p:", [[round(x,3) for x in r] for r in pr.tolist()])
    print(" col p:", [[round(x,3) for x in r] for r in pc.T.tolist()])
    print(f" loss_img={li:.3f} loss_txt={lt:.3f}"
          f" loss={(li+lt)/2:.3f}")
import math
print("ln3 =", round(math.log(3),3))
print("exp:", [round(math.exp(v),3) for v in [0.8,0.3,0.1]])
