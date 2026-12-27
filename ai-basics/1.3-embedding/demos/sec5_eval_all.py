# 对应文章:第五节最后「gensim 在全部题上(词表里有四个词的 17,827 道)的准确率是 28.5%」。
# 来源:原始脚本 x_eval.py。原脚本的「自写」部分读的是本机更早一次训练的 small_W.npy(当时答对 701 道,和文章 707 道不是同一次训练),
# 这里改成读 skipgram.py 生成的 article_W.npy,词表用和 skipgram.py 相同的三行重新算出来。gensim 部分没有改。
# 运行:在 1.3-embedding 目录下先跑 skipgram.py 和 demos/sec5_gensim_w2v.py,再 python demos/sec5_eval_all.py(需要联网下载 questions-words.txt)。输出 x_eval.json。
import sys,pickle,json
from collections import Counter
import numpy as np
from gensim.models import Word2Vec
W=np.load("article_W.npy")
vocab = [w for w, c in Counter(open("text8").read().split()[:2_000_000]).most_common() if c >= 5]   # 和 skipgram.py 同样的词表
w2i={w:i for i,w in enumerate(vocab)}
Wn=W/np.linalg.norm(W,axis=1,keepdims=True)
g=Word2Vec.load("w2v_sg.model").wv
# 官方 questions-words 类比集
import urllib.request
url="https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt"
try: txt=urllib.request.urlopen(url,timeout=30).read().decode()
except Exception as ex:
    import subprocess; txt=subprocess.check_output(["curl","-sL","-m","30",url]).decode()
sec=None; Q={}
for ln in txt.split("\n"):
    if ln.startswith(":"): sec=ln[2:].strip(); Q[sec]=[]
    elif ln.strip(): Q[sec].append(ln.lower().split())
print("类别数",len(Q),"题数",sum(len(v) for v in Q.values()))
def small_ok(a,b,c,d):
    if any(x not in w2i for x in (a,b,c,d)): return None
    v=Wn[w2i[b]]-Wn[w2i[a]]+Wn[w2i[c]]; v/=np.linalg.norm(v); s=Wn@v
    for x in (a,b,c): s[w2i[x]]=-9
    return vocab[int(np.argmax(s))]==d
def gens_ok(a,b,c,d):
    if any(x not in g for x in (a,b,c,d)): return None
    r=g.most_similar(positive=[b,c],negative=[a],topn=1)[0][0]; return r==d
res={}
for name,fn in [("自写 skip-gram(200万词,64维)",small_ok),("gensim word2vec(1700万词,100维)",gens_ok)]:
    tot=cov=ok=0; per={}
    for sec,qs in Q.items():
        t=c=o=0
        for a,b,cc,d in qs:
            t+=1; r=fn(a,b,cc,d)
            if r is not None: c+=1; o+=bool(r)
        per[sec]=(t,c,o); tot+=t; cov+=c; ok+=o
    res[name]=dict(total=tot,covered=cov,correct=ok,per=per)
    print(name,"题数",tot,"词都在词表里",cov,"答对",ok,"准确率(只算覆盖的)",round(100*ok/cov,1),"%")
json.dump(res,open("x_eval.json","w"),ensure_ascii=False)
print("== 分类别 准确率(只算覆盖的)")
for sec in Q:
    row=[sec]
    for name in res:
        t,c,o=res[name]["per"][sec]; row.append("%s/%s=%s"%(o,c,round(100*o/c) if c else "-"))
    print(*row)
