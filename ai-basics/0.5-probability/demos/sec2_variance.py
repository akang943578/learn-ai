# 对应文章:第二节「方差:一堆数有多分散」。
# 来源:文章第二节的代码块,原样,只补了 import。
# 运行:在 0.5-probability 目录下 python demos/sec2_variance.py
# 输入:无。
import numpy as np

d = np.array([2,4,4,4,5,5,7,9.])
print(d.mean(), ((d - d.mean())**2).mean(), np.sqrt(((d - d.mean())**2).mean()))
