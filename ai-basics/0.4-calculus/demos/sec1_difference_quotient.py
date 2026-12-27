# 对应文章:第一节「导数:此刻变化得有多快」,x² 在 x=3 处的差商。
# 来源:文章第一节的代码块,原样。
# 运行:在 ai-basics/0.4-calculus 目录下 python demos/sec1_difference_quotient.py
# 输入:无。
f = lambda x: x**2
for h in [1, 0.1, 0.01, 0.001, 1e-5]:
    print(h, (f(3+h) - f(3)) / h)
