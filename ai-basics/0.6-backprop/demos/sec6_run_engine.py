# 对应文章:第六节「跑一下」,用手写引擎 engine.py 算旋钮机器的例子,再测"一个变量用多次"。
# 来源:文章第六节「跑一下」的代码块,原样;补了 from engine import Value。
#   最后三行是同一小节正文里的行内代码 `x = Value(3.); L = x*x + x; L.backward()`,
#   正文写了结果"L = 12.0,x.grad = 7.0",打印那一行是整理时补的。
# 运行:在 0.6-backprop 目录下 PYTHONPATH=. python demos/sec6_run_engine.py。需要 engine.py。
from engine import Value

x = Value(2.); w = Value(3.); b = Value(1.)
z = w*x; u = z+b; e = u-10; L = e**2
L.backward()
print(z.data, u.data, e.data, L.data)
print(z.grad, u.grad, e.grad, w.grad, b.grad, x.grad)

x = Value(3.); L = x*x + x; L.backward()
print(L.data, x.grad)  # 整理时补的打印
