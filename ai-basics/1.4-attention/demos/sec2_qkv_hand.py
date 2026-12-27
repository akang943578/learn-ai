# 对应文章:第二节「一个手算的例子」「做法一」「做法二」「为什么 K 和 V 要分成两个」(cat、mat、it 五个特征)。
# 来源:原始脚本 qkv5.py,原样。
# 运行:在 1.4-attention 目录下 python demos/sec2_qkv_hand.py。不需要输入,会在当前目录写 qkv5.json(画图用,不提交)。
import torch, math, json, torch.nn.functional as F
torch.set_printoptions(precision=3, sci_mode=False)
feat=["名词","有生命","代词","单数","是猫"]
words=["cat","mat","it"]
X=torch.tensor([[1,1,0,1,1],   # cat
                [1,0,0,1,0],   # mat
                [0,0,1,1,0]],dtype=torch.float)  # it
# ---- A. 直接拿 x 比 ----
S=X@X.T; print("A) x·x:\n",S); print("   it 行 softmax:",[round(v,3) for v in F.softmax(S[2],-1).tolist()],"(顺序 cat,mat,it)")
print("   对称:",bool(torch.equal(S,S.T)))
# ---- B. 乘矩阵 ----
WQ=torch.zeros(5,2); WQ[2]=torch.tensor([1.,2.])        # 代词 -> 查询"名词×1 + 有生命×2"
WK=torch.zeros(5,2); WK[0,0]=1; WK[1,1]=1               # K 只保留 名词、有生命
WV=torch.zeros(5,2); WV[3,0]=1; WV[4,1]=1               # V 只保留 单数、是猫
Q=X@WQ; K=X@WK; V=X@WV
print("B) Q:\n",Q,"\n   K:\n",K,"\n   V:\n",V)
S2=Q@K.T; print("   Q K^T:\n",S2); print("   对称:",bool(torch.equal(S2,S2.T)),"| it->cat",float(S2[2,0]),"cat->it",float(S2[0,2]))
W=F.softmax(S2,-1); print("   不除√d 的权重 it 行:",[round(v,3) for v in W[2].tolist()])
W2=F.softmax(S2/math.sqrt(2),-1); print("   除 √2 后 it 行:",[round(v,3) for v in W2[2].tolist()])
out=W2@V; print("   输出(除√2):\n",out)
print("   it 的新向量 =",[round(v,3) for v in out[2].tolist()],"  含义:(单数, 是猫)")
print("   手算:",round(float(W2[2,0]*V[0,1]+W2[2,1]*V[1,1]+W2[2,2]*V[2,1]),3))
json.dump(dict(X=X.tolist(),S=S.tolist(),S2=S2.tolist(),W2=W2.tolist(),out=out.tolist(),Q=Q.tolist(),K=K.tolist(),V=V.tolist(),wd=F.softmax(S[2],-1).tolist()),open("qkv5.json","w"))
