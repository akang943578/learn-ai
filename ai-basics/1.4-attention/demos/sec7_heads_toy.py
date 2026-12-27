# 对应文章:第七节「为什么一个头不够」(cat、sat、mat、it 的单头和两个头对比)。
# 来源:原始脚本 heads_toy.py,原样。
# 运行:在 1.4-attention 目录下 python demos/sec7_heads_toy.py。不需要输入,会写 heads_toy.json(画图用,不提交)。
import torch, math, json, torch.nn.functional as F
torch.set_printoptions(precision=3, sci_mode=False)
words=["cat","sat","mat","it"]
feat=["名词","有生命","动词","代词","是猫","在坐"]
X=torch.tensor([[1,1,0,0,1,0],   # cat
                [0,0,1,0,0,1],   # sat
                [1,0,0,0,0,0],   # mat
                [0,0,0,1,0,0]],dtype=torch.float)  # it
def pick(rows,cols):  # 从 6 个特征里取出若干列,可带系数
    W=torch.zeros(6,len(cols))
    for j,spec in enumerate(cols):
        for r,c in spec: W[r,j]=c
    return W
IT=3
# ---- 单头:只有一套 W_Q W_K W_V ----
WQ=pick(6,[[(3,1)],[(3,2)],[(3,3)],[]]);   # 代词 -> 查询 (名词1, 有生命2, 动词3, 0)
WK=pick(6,[[(0,1)],[(1,1)],[(2,1)],[(3,1)]])  # K 保留 名词 有生命 动词 代词
WV=pick(6,[[(4,1)],[(5,1)]])                  # V 交出 是猫, 在坐
Q,K,V=X@WQ,X@WK,X@WV
S=Q@K.T/math.sqrt(4); w=F.softmax(S[IT],-1); out=w@V
print("单头: it 的权重",dict(zip(words,[round(v,3) for v in w.tolist()])),"-> 输出(是猫,在坐)=",[round(v,3) for v in out.tolist()])
# ---- 两个头 ----
# 头 1 指代头:找 名词/有生命,交出 是猫
WQ1=pick(6,[[(3,1)],[(3,2)]]); WK1=pick(6,[[(0,1)],[(1,1)]]); WV1=pick(6,[[(4,1)]])
# 头 2 动作头:找 动词,交出 在坐
WQ2=pick(6,[[(3,3)],[]]);      WK2=pick(6,[[(2,1)],[(3,1)]]); WV2=pick(6,[[(5,1)]])
res=[]
for nm,(a,b,c) in {"头1(指代头)":(WQ1,WK1,WV1),"头2(动作头)":(WQ2,WK2,WV2)}.items():
    q,k,v=X@a,X@b,X@c; s=q@k.T/math.sqrt(2); ww=F.softmax(s[IT],-1); o=ww@v; res.append((nm,ww,o))
    print(nm,"it 的权重",dict(zip(words,[round(x,3) for x in ww.tolist()])),"-> 输出",[round(x,3) for x in o.tolist()])
cat=torch.cat([res[0][2],res[1][2]]); print("拼起来(是猫,在坐)=",[round(x,3) for x in cat.tolist()])
json.dump(dict(words=words,single_w=w.tolist(),single_out=out.tolist(),h1_w=res[0][1].tolist(),h2_w=res[1][1].tolist(),h1_o=res[0][2].tolist(),h2_o=res[1][2].tolist()),open("heads_toy.json","w"))
