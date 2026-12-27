# 对应文章:第十节「逆矩阵:撤销一次变换」。
# 来源:文章这一小节的代码块,补了 import,补了两个变量:
#       A = [[2, 1], [0, 1]](第六节的 A,文章输出的逆 [[0.5,-0.5],[0,1]] 就是它的);
#       Sing = [[1, 2], [2, 4]](「行列式等于 0」那一小节压扁平面的矩阵 S)。
#       最后一行故意报 _LinAlgError,退出码是 1。
# 运行:在 ai-basics/0.3-linear-algebra 下 python demos/sec10_3_inverse.py
# 输入:无。
import torch

A = torch.tensor([[2.,1.],[0.,1.]])      # 补:第六节的 A
Sing = torch.tensor([[1.,2.],[2.,4.]])   # 补:行列式为 0 的 S

print(torch.linalg.inv(A).tolist(), (A @ torch.linalg.inv(A)).round(decimals=4).tolist())
torch.linalg.inv(Sing)
