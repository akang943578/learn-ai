# 对应文章:第十二节「常见的坑」的坑 1 和坑 2。
# 来源:文章第十二节的两个代码块,按顺序合并,补了 import。
#       文章里这几行是交互式写法(只写表达式,结果写在注释里),
#       放进脚本后不会显示,所以每个表达式外面套了一层 print(),表达式本身没改。
# 运行:在 0.5-probability 目录下 python demos/sec12_pitfalls.py
# 输入:无。
import torch
import torch.nn.functional as F

print(torch.log(torch.tensor(0.)))     # -inf

big = torch.tensor([1000., 0., -1000.])
print(F.softmax(big, 0))                 # [1.0, 0.0, 0.0]
print(torch.log(F.softmax(big, 0)))      # [0.0, -inf, -inf]
print(F.log_softmax(big, 0))             # [0.0, -1000.0, -2000.0]
