# 对应文章:4.3 小节(角度范围实验)。
# 来源:写文章时的原始脚本,只加了文件头注释。
# 运行:在本目录下 python rope_range.py
# 输入:无,numpy。几秒。
import numpy as np
d=64; base=10000.0; L=512; Lp=2048
i=np.arange(d//2); th=base**(-2*i/d)
print("d=%d base=%g L=%d L'=%d pairs=%d"%(d,base,L,Lp,d//2))
print("theta_0=%.4f theta_31=%.6f"%(th[0],th[-1]))
lim=L*th  # 训练见过的角度上限(位置 0..L)
full=lim>=2*np.pi   # 训练内已转满一圈的维度对,任何角度都见过
print("pairs with >=1 full turn within L:",full.sum(),"of",len(th))
def unseen(maxpos,scale=1.0):
    return (~full)&((maxpos-1)*scale*th>lim)
res={}
for name,mp,sc in [("train 0..511",512,1.0),("extrapolate 0..2047",2048,1.0),("interpolate 0..2047 x L/L'",2048,L/Lp)]:
    u=unseen(mp,sc); res[name]=u; print("%-30s unseen-angle pairs: %2d / %d"%(name,u.sum(),len(th)))
print("max angle of slowest pair (rad): train %.4f extrap %.4f interp %.4f"%(511*th[-1],2047*th[-1],2047*th[-1]*L/Lp))
np.save("th.npy",th)
