# 对应文章:第二节「大数定律:次数越多,越接近理论值」。
# 来源:文章第二节的代码块,原样。补了 import,并补了片段里没定义的 n:
#       用 for 循环依次取文章里的 60、6000、600000。
# 文章没有给随机种子,也没有给打印成表格的那段代码,所以每次运行的数字都不同,
# 打印格式也是 tensor 原样,不是文章里那张表的格式。
# 运行:在 0.5-probability 目录下 python demos/sec2_law_of_large_numbers.py
# 输入:无。
import torch

for n in [60, 6000, 600000]:
    d = torch.randint(1, 7, (n,)).float()
    print(d.mean(), d.var(unbiased=False))
