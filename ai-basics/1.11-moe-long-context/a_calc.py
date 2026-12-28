# 对应文章:1.2 小节(一个 token 过一层 MoE 的手算,以及 GPT-2 小号一层前馈换成 8 专家的参数账)。
# 来源:写文章时的原始脚本,只加了文件头注释。
# 运行:在本目录下 python a_calc.py
# 输入:无。几秒。
import numpy as np
lg=np.array([1.0,0.2,2.0,-0.5,1.5,0.0,0.8,-1.0])
e=np.exp(lg); p=e/e.sum()
print("softmax:", " ".join(f"{x:.3f}" for x in p), "sum", round(p.sum(),3))
top=np.argsort(-p)[:2]; print("top2 idx", top, "p", p[top].round(3))
w=p[top]/p[top].sum(); print("weights", w.round(3))
o=np.array([[1.0,0.0],[0.0,2.0]]); y=w[0]*o[0]+w[1]*o[1]; print("out", y.round(3))
# params
d,h,E,k=768,3072,8,2
ffn=d*h+h+h*d+d; router=d*E
tot=E*ffn+router; act=k*ffn+router
print("ffn",ffn,"router",router)
print("dense layer",ffn,"moe total",tot,"moe active",act)
print("total/dense",round(tot/ffn,3),"active/dense",round(act/ffn,3))
print("12 layers dense ffn",12*ffn,"moe total",12*tot,"active",12*act)
print("flops/token fwd ~2*active:",2*act,"dense",2*ffn)
for n,t,a in [("Mixtral",47,13),("DeepSeek-V3",671,37)]: print(n,round(a/t*100,1),"%")
# router demo: 4 tokens x 8 experts
rng=np.random.default_rng(0); L=rng.normal(size=(4,8)); print([sorted(np.argsort(-r)[:2].tolist()) for r in L])
