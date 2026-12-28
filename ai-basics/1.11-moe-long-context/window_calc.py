# 对应文章:5.3 小节(滑动窗口的格子数和 KV 缓存)。
# 来源:写文章时的原始脚本,只加了文件头注释。
# 运行:在本目录下 python window_calc.py
# 输入:无。几秒。
T=32768; W=4096
full=T*(T+1)//2
win=W*(W+1)//2+(T-W)*W
print("T=%d W=%d"%(T,W))
print("full causal cells:",full)
print("window cells:",win," ratio %.3f"%(win/full))
L=32;kv=8;hd=128;b=2
per=2*L*kv*hd*b
print("Mistral-style per-token KV bytes:",per)
print("KV full T: %.2f GiB, window W: %.0f MiB"%(per*T/2**30,per*W/2**20))
print("receptive field W*layers:",W*L)
