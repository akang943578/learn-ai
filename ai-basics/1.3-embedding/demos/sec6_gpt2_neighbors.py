# 对应文章:第六节「GPT-2 的真实嵌入矩阵」:几对 token 的余弦、随机 token 的平均余弦 0.27、近邻表、类比和「不排除输入词」的对比。
# 来源:原始脚本 x_gpt2.py。只删掉了第一行把本机 tiktoken 目录加进 sys.path 的代码。
# 运行:在 1.3-embedding 目录下先跑 demos/sec6_gpt2_wte.py 得到 gpt2_wte.npy,再 python demos/sec6_gpt2_neighbors.py
import numpy as np, tiktoken
e=tiktoken.get_encoding("gpt2"); W=np.load("gpt2_wte.npy")
Wn=W/np.linalg.norm(W,axis=1,keepdims=True)
def tid(s):
    ids=e.encode(s); return ids[0] if len(ids)==1 else None
def tok(i): return repr(e.decode([i]))
def nn(s,k=8):
    i=tid(s); 
    if i is None: return "多 token"
    sims=Wn@Wn[i]; o=np.argsort(-sims)[1:k+1]; return [(e.decode([j]),round(float(sims[j]),2)) for j in o]
print("向量范数 均值",W.__class__, round(float(np.linalg.norm(W,axis=1).mean()),2))
for w in [" king"," Paris"," cat"," good"," Monday"," 1999"," python"]:
    print(repr(w),tid(w),nn(w))
def ana(a,b,c,k=6):
    ia,ib,ic=tid(a),tid(b),tid(c)
    if None in (ia,ib,ic): return "多 token"
    v=Wn[ib]-Wn[ia]+Wn[ic]; v/=np.linalg.norm(v); s=Wn@v
    for i in (ia,ib,ic): s[i]=-9
    o=np.argsort(-s)[:k]; return [(e.decode([j]),round(float(s[j]),2)) for j in o]
for a,b,c in [(" man"," king"," woman"),(" France"," Paris"," Italy"),(" Paris"," France"," Rome"),(" big"," bigger"," small"),(" good"," better"," bad")]:
    print(a,"->",b,"::",c,"->",ana(a,b,c))
# 同一个词大小写/空格
for a,b in [(" king","king"),(" king"," King"),(" king"," queen"),(" king"," banana"),(" cat"," dog"),(" cat"," the")]:
    ia,ib=tid(a),tid(b); print(repr(a),repr(b),None if None in(ia,ib) else round(float(Wn[ia]@Wn[ib]),3))
rng=np.random.default_rng(0); idx=rng.choice(50000,3000); s=Wn[idx]@Wn[idx].T; print("随机 token 对的余弦 均值",round(float(s[np.triu_indices(3000,1)].mean()),3))
