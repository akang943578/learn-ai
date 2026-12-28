# 对应文章:4.1 小节(RoPE 手算表)。
# 来源:写文章时的原始脚本,只加了文件头注释。
# 运行:在本目录下 python rope_hand.py
# 输入:无。几秒。
import numpy as np
th=0.5
q=np.array([1.0,0.5]); k=np.array([0.8,-0.4])
def rot(v,a):
    c,s=np.cos(a),np.sin(a); return np.array([c*v[0]-s*v[1], s*v[0]+c*v[1]])
print("q =",q,"k =",k,"theta =",th)
print("no rotation q.k = %.4f"%(q@k))
for m,n in [(1,0),(5,4),(3,0)]:
    a=rot(q,m*th); b=rot(k,n*th)
    print("m=%d n=%d m-n=%d"%(m,n,m-n))
    print("  q'=(%.4f,%.4f) k'=(%.4f,%.4f) dot=%.4f"%(a[0],a[1],b[0],b[1],a@b))
