# 对应文章:第五节「余弦相似度:只比方向,不比长短」。
# 来源:文章第五节的代码块,补了 import,
#       补了 Et:按正文的「玩具词向量」表建的字典(词 -> 3 个数的张量)。
#       左图的两两余弦相似度没有对应代码块,没有放进来。
# 运行:在 ai-basics/0.3-linear-algebra 下 python demos/sec5_cosine.py
# 输入:无。
import torch

Et = {  # 补:正文表格里的四个玩具词向量
    "猫": torch.tensor([0.9, 0.8, 0.1]),
    "狗": torch.tensor([0.85, 0.75, 0.2]),
    "汽车": torch.tensor([0.1, 0.2, 0.95]),
    "卡车": torch.tensor([0.15, 0.1, 0.9]),
}
print("点积", (Et["猫"]@Et["狗"]).item(), " 猫放大10倍后:", (Et["猫"]*10@Et["狗"]).item())
