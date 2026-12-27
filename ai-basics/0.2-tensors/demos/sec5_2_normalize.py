# 对应文章:5.2 小节「归一化:让输入的尺度一致」,包括身高体重的小例子和「用广播一行写完」。
# 来源:文章 5.2 小节的两个代码块,按顺序合并,只补了 import。
# 运行:在 0.2-tensors 目录下 python demos/sec5_2_normalize.py
# 输入:无。
# 第二段用 torch.randn 但文章没有设随机种子,所以每次运行打印的均值和标准差都略有不同。
import torch

X = torch.tensor([[150.,45.],[160.,55.],[170.,65.],[180.,80.],[190.,95.]])
print(X.mean(0), X.std(0))
Xs = (X-X.mean(0))/X.std(0)
Xm = (X-X.min(0).values)/(X.max(0).values-X.min(0).values)

X = torch.randn(1000,3)*torch.tensor([1.,10.,100.]) + torch.tensor([0.,5.,-50.])
Xn = (X-X.mean(0))/X.std(0)
print(X.mean(0), X.std(0))
print(Xn.mean(0), Xn.std(0))
