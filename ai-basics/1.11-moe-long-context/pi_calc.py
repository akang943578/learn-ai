# 对应文章:5.2 小节(位置插值前后最慢一对维度的角度)。
# 来源:写文章时的原始脚本,只加了文件头注释。
# 运行:在本目录下 python pi_calc.py
# 输入:无,numpy。几秒。
import numpy as np
d=64; base=10000.0; L=2048; Lp=8192; s=L/Lp
th=base**(-2*np.arange(d//2)/d)
t=th[-1]  # 最慢的一对
print("d=%d L=%d L'=%d scale=%.2f"%(d,L,Lp,s))
print("slowest theta_31=%.6f rad/pos"%t)
print("train max angle (pos 2047): %.4f"%(2047*t))
for m in [100,2047,6000,8191]:
    print("m=%4d  direct %.4f  interp %.4f"%(m,m*t,m*s*t))
print("gap between neighbours: direct %.6f interp %.6f"
      %(t,t*s))
full=L*th>=2*np.pi
def unseen(maxpos,sc):
    return int(((~full)&((maxpos-1)*sc*th>L*th)).sum())
print("pairs full turn in train:",int(full.sum()),"/ 32")
print("unseen pairs  direct 0..8191:",unseen(Lp,1.0),"/ 32")
print("unseen pairs  interp 0..8191:",unseen(Lp,s),"/ 32")
