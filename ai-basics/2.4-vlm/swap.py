# 对应文章:2.4 第一节 1.4(把占位 token 的位置换成图像向量)。
# 来源:写文章时的原始脚本,玩具尺寸,演示 VLM 里拼序列的那一步。
# 运行:python swap.py(CPU,1 秒)
# 输入:无。
import torch
torch.manual_seed(0)
PAD = 9                                # 手设:占位 token 的编号
emb = torch.nn.Embedding(10, 4)        # 玩具嵌入表:10 个词,每个 4 维
ids = torch.tensor([1, 2, PAD, PAD, PAD, 3])   # 文字 2 个 + 占位 3 个 + 文字 1 个
img_vec = torch.full((3, 4), 7.0)      # 假装是投影层输出的 3 个图像向量
x = emb(ids)                           # 先全部查表,形状 (6, 4)
mask = ids == PAD
x[mask] = img_vec                      # 占位的位置整行换掉
print("ids ", ids.tolist())
print("mask", mask.int().tolist())
for i, row in enumerate(x.tolist()):
    print(i, [round(v, 2) for v in row])
