# 对应文章:第二节「Python 最小集」1~9 小节(值和类型、f-string、数字运算、字符串切片、列表元组字典集合、循环、函数、推导式、类、导入模块和读写文件)。
# 来源:文章第二节的 python 代码块,按出现顺序合并,原样,没有补任何东西。
# 运行:在 0.1-python-env 目录下 python demos/sec2_python_basics.py
# 输入:无。会在当前目录写一个 hi.txt(第 9 小节),不提交。
age = 20
price = 3.5
name = "小明"
ok = True
for v in (age, price, name, ok, None):
    print(repr(v), type(v).__name__)

print(f"{name}今年{age}岁,价格 {price:.2f}")

print(7/2, 7//2, 7%2, 2**10)
print(0.1+0.2, 0.1+0.2==0.3, round(0.1+0.2,2))

s = "deep learning"
print(s.upper(), s.split(), len(s), s[0], s[-1], s[0:4], s[::-1])

nums = [10,20,30,40,50]
print(nums[0], nums[-1], nums[1:3], nums[:2], nums[::2])
nums.append(60); print(nums)
t = (1,2); x,y = t; print(x,y)
d = {"lr":0.01, "epochs":3}; d["bs"] = 32
print(d, d["lr"], d.get("none","默认"))
print(set([1,2,2,3,3]))

for i, n in enumerate(["a","b","c"]): print(i, n)
for a, b in zip([1,2,3], ["x","y","z"]): print(a, b)

def area(w, h=1): return w*h
print(area(3), area(3,4), area(h=5,w=2))
def stats(xs): return min(xs), max(xs), sum(xs)/len(xs)
lo, hi, mean = stats([3,1,4,1,5]); print(lo, hi, mean)

print([n*n for n in range(6)], [n for n in range(10) if n%2==0], {w:len(w) for w in ["ab","cde"]})

class Counter:
    def __init__(self, start=0): self.n = start
    def add(self, k=1): self.n += k; return self
    def __call__(self, x): return x + self.n

c = Counter(10); c.add(5); print(c.n, c(1))

import math, random
print(math.sqrt(2), math.pi)
random.seed(0); print(random.random(), random.randint(1,6))
with open("hi.txt","w") as f: f.write("第一行\n第二行\n")
with open("hi.txt") as f: print(f.read().splitlines())
