# 对应文章:第五节「成片聚类」(48 个词各找 3 个最近邻,86.8% 同类)和「类比:国王 - 男人 + 女人」里差向量的余弦(0.35、0.38、0.52)。
# 来源:原始脚本 x_more.py。删掉了第一行的 sys.path 设置和最后一行(从本机另一次训练的结果文件导出损失曲线数据,文章正文没有用到)。
# 运行:在 1.3-embedding 目录下先跑 demos/sec5_gensim_w2v.py 得到 w2v_sg.model,再 python demos/sec5_cluster_diffvec.py
import json
import numpy as np
from gensim.models import Word2Vec
g=Word2Vec.load("w2v_sg.model").wv
groups={"国家":["france","germany","italy","spain","japan","china","russia","india"],"首都":["paris","berlin","rome","madrid","tokyo","beijing","moscow","delhi"],
 "星期月份":["monday","tuesday","wednesday","thursday","friday","january","march","june"],"数字":["one","two","three","four","five","six","seven","eight"],
 "动物":["dog","cat","horse","cow","pig","sheep","bird","fish"],"颜色":["red","blue","green","yellow","black","white","orange","purple"]}
ws=[(w,k) for k,(n,l) in enumerate(groups.items()) for w in l if w in g]
print("词数",len(ws),"缺失",[w for l in groups.values() for w in l if w not in g])
X=np.array([g.get_vector(w,norm=True) for w,_ in ws]); S=X@X.T; np.fill_diagonal(S,-9)
lab=np.array([k for _,k in ws]); hit=tot=0
for i in range(len(ws)):
    for j in np.argsort(-S[i])[:3]: tot+=1; hit+=lab[j]==lab[i]
print("每个词的 3 个最近邻(只在这批词里找)属于同组:",hit,"/",tot,round(100*hit/tot,1),"% | 随机基线",round(100*7/47,1),"%")
def cos(a,b): return float(a@b/np.linalg.norm(a)/np.linalg.norm(b))
v=g.get_vector
print("差向量夹角余弦: woman-man vs queen-king",round(cos(v("woman")-v("man"),v("queen")-v("king")),2))
print("paris-france vs rome-italy",round(cos(v("paris")-v("france"),v("rome")-v("italy")),2),"| paris-france vs tokyo-japan",round(cos(v("paris")-v("france"),v("tokyo")-v("japan")),2))
print("随机差向量余弦均值",round(float(np.mean([cos(v(a)-v(b),v(c)-v(d)) for a,b,c,d in [tuple(np.random.default_rng(i).choice(list(g.key_to_index)[:5000],4)) for i in range(300)]])),3))
print("向量范数 gensim 均值",round(float(np.linalg.norm(g.vectors,axis=1).mean()),2))
