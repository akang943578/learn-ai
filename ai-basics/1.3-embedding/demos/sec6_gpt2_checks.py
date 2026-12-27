# 对应文章:第二节「one-hot 乘矩阵和查表在 1e-5 内一致」、第四节「余弦、欧氏距离、点积给出的 king 近邻」、第六节「手工选的 10 道类比题」。
# 来源:原始脚本 x_extra.py。只删掉了第一行把本机 tiktoken 目录加进 sys.path 的代码。
# 运行:在 1.3-embedding 目录下先跑 demos/sec6_gpt2_wte.py 得到 gpt2_wte.npy,再 python demos/sec6_gpt2_checks.py
import numpy as np, tiktoken, json
e=tiktoken.get_encoding("gpt2"); W=np.load("gpt2_wte.npy")
Wn=W/np.linalg.norm(W,axis=1,keepdims=True)
def tid(s):
    ids=e.encode(s); return ids[0] if len(ids)==1 else None
# 一个一个 token 的 one-hot 与嵌入查表等价
import torch
E=torch.nn.Embedding.from_pretrained(torch.tensor(W))
i=tid(" king"); oh=torch.zeros(50257); oh[i]=1
print("查表==one-hot乘矩阵:",bool(torch.allclose(E(torch.tensor(i)),oh@torch.tensor(W),atol=1e-5)))
# 余弦 vs 欧氏 vs 点积:king 的近邻是否一致
v=Wn[i]; cos=np.argsort(-(Wn@v))[1:6]
eu=np.argsort(np.linalg.norm(W-W[i],axis=1))[1:6]
dot=np.argsort(-(W@W[i]))[1:6]
f=lambda a:[e.decode([j]) for j in a]
print("cos",f(cos)); print("euclid",f(eu)); print("dot",f(dot))
# 范数与词频:低编号(常见)token 的范数
n=np.linalg.norm(W,axis=1)
for a,b in [(0,1000),(1000,10000),(10000,40000),(40000,50256)]: print("编号",a,b,"平均范数",round(float(n[a:b].mean()),2))
# 单字节 token 是否彼此接近
print("最短/最长范数",round(float(n.min()),2),round(float(n.max()),2))
# 空格+词 与 无空格词 的相似度分布
pairs=[(" "+w,w) for w in ["king","queen","cat","dog","run","good","city","water","house","time"]]
print([round(float(Wn[tid(a)]@Wn[tid(b)]),2) for a,b in pairs if tid(a) and tid(b)])
# 类比准确率小测试
cases=[(" man"," king"," woman"," queen"),(" France"," Paris"," Italy"," Rome"),(" Japan"," Tokyo"," Germany"," Berlin"),(" big"," bigger"," small"," smaller"),(" good"," better"," bad"," worse"),(" walk"," walked"," run"," ran"),(" boy"," girl"," brother"," sister"),(" he"," she"," him"," her"),(" Spain"," Madrid"," Russia"," Moscow"),(" cat"," cats"," dog"," dogs")]
ok=0
for a,b,c,d in cases:
    ids=[tid(x) for x in (a,b,c,d)]
    if None in ids: print("跳过",a,b,c,d); continue
    v=Wn[ids[1]]-Wn[ids[0]]+Wn[ids[2]]; v/=np.linalg.norm(v); s=Wn@v
    for k in ids[:3]: s[k]=-9
    top=int(np.argmax(s)); r=int((s>s[ids[3]]).sum())+1
    ok+=top==ids[3]; print(a,b,c,"->",repr(e.decode([top])),"期望",repr(d),"期望的排名",r)
print("首位命中",ok,"/",len(cases))
