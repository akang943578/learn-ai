# 对应文章:第三节「四个最常见的坑」的坑 1(变量是标签)和坑 2(可变的默认参数)。
# 来源:文章坑 1、坑 2 的 python 代码块,按顺序合并,原样。坑 3、坑 4 没有新代码。
# 运行:在 0.1-python-env 目录下 python demos/sec3_pitfalls.py
# 输入:无。
a = [1,2,3]; b = a; b.append(4)
print(a, a is b)
c2 = a.copy(); c2.append(5)
print(a, c2)

def bad(x, l=[]): l.append(x); return l
print(bad(1), bad(2))
def good(x, l=None):
    l = [] if l is None else l; l.append(x); return l
print(good(1), good(2))
