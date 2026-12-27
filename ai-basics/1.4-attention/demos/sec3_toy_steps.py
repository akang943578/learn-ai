# 对应文章:第三节「公式,以及一个手算的小例子」(词0、词1、词2 三个 2 维向量,Q=K=V=X)。
# 来源:原始脚本 toy.py,原样。
# 运行:在 1.4-attention 目录下 python demos/sec3_toy_steps.py。不需要输入。
import torch, torch.nn.functional as F, math
torch.set_printoptions(precision=4, sci_mode=False)
# 三个"词"的向量(2 维,手工编的),用它们直接当 Q=K=V 演示加权平均
X = torch.tensor([[1.0, 0.0],   # 词 0
                  [0.8, 0.6],   # 词 1(和词 0 比较像)
                  [0.0, 1.0]])  # 词 2
scores = X @ X.T
print("scores=QK^T\n", scores)
d = X.shape[1]
scaled = scores / math.sqrt(d); print("scaled\n", scaled)
w = F.softmax(scaled, dim=-1); print("weights\n", w, "每行和", w.sum(-1))
out = w @ X; print("out\n", out)
# 第 0 个词的输出手算
print("手算第0行:", w[0,0].item(), w[0,1].item(), w[0,2].item(), "->", (w[0,0]*X[0]+w[0,1]*X[1]+w[0,2]*X[2]).tolist())
