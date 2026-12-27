# 对应文章:第五节「类比到底有多准」的六道题表(gensim 前三名)、man : king :: woman 的前五名,以及多义词 python、bank 和反义词 good 的近邻。
# 来源:原始脚本 x_cases.py。原脚本的「自写」部分读的是本机更早一次训练的结果(small_W.npy、small_meta.pkl),
# 这里改成读 skipgram.py 生成的 article_W.npy,词表用和 skipgram.py 相同的三行重新算出来。gensim 部分没有改。
# 运行:在 1.3-embedding 目录下先跑 skipgram.py 和 demos/sec5_gensim_w2v.py,再 python demos/sec5_analogy_cases.py
import sys,pickle
from collections import Counter
import numpy as np
from gensim.models import Word2Vec
W=np.load("article_W.npy")
vocab = [w for w, c in Counter(open("text8").read().split()[:2_000_000]).most_common() if c >= 5]   # 和 skipgram.py 同样的词表
w2i={w:i for i,w in enumerate(vocab)}
Wn=W/np.linalg.norm(W,axis=1,keepdims=True); g=Word2Vec.load("w2v_sg.model").wv
def small(a,b,c,k=5):
    v=Wn[w2i[b]]-Wn[w2i[a]]+Wn[w2i[c]]; v/=np.linalg.norm(v); s=Wn@v
    for x in (a,b,c): s[w2i[x]]=-9
    o=np.argsort(-s)[:k]; return [(vocab[j],round(float(s[j]),2)) for j in o]
for a,b,c in [("man","king","woman"),("france","paris","italy"),("france","paris","japan"),("big","bigger","small"),("walk","walked","run"),("good","better","bad"),("brother","sister","son"),("usa","dollar","japan")]:
    try: g_=[(w,round(s,2)) for w,s in g.most_similar(positive=[b,c],negative=[a],topn=5)]
    except KeyError as ex: g_=str(ex)[:40]
    try: s_=small(a,b,c)
    except KeyError as ex: s_=str(ex)[:40]
    print(a,"->",b,"::",c,"-> ?\n   自写:",s_,"\n   gensim:",g_)
print("== 相似度")
for a,b in [("king","queen"),("king","man"),("king","banana"),("one","two"),("france","paris"),("good","bad"),("good","great")]:
    sg=float(g.similarity(a,b)); ss=float(Wn[w2i[a]]@Wn[w2i[b]]); print(a,b,"自写",round(ss,2),"gensim",round(sg,2))
print("词表",len(vocab),len(g),"gensim 向量形状",g.vectors.shape,"自写",W.shape)
# 多义词
for w in ["bank","apple","python","java","mouse"]:
    if w in g: print(w,"gensim 近邻",[x for x,_ in g.most_similar(w,topn=8)])
# 反义词
for w in ["good","hot","big"]:
    print(w,[x for x,_ in g.most_similar(w,topn=6)])
