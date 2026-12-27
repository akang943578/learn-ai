# 对应文章:第五节「为什么要在意速度」,1000 万个整数求和的三种写法。
# 来源:写文章时的原始脚本 speed.py,原样。文章里的三行代码块是从它里面摘的。
# 运行:在 0.1-python-env 目录下 python demos/sec5_speed.py。约 1~2 秒,用时和机器有关。
# 输入:无。列表 xs 有 1000 万个整数,约占 400 MB 内存。
import time, sys
N=10_000_000
xs=list(range(N))
def t(f):
    s=time.perf_counter(); r=f(); return r, time.perf_counter()-s
def loop():
    tot=0
    for v in xs: tot+=v
    return tot
r1,t1=t(loop); r2,t2=t(lambda: sum(xs)); r3,t3=t(lambda: sum([v for v in xs]))
print(sys.version.split()[0], r1==r2==r3, f"for循环 {t1:.3f}s  sum() {t2:.3f}s  推导式再sum {t3:.3f}s  比值 {t1/t2:.1f}x")
