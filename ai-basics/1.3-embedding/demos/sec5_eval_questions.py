# 对应文章:第五节「类比到底有多准」:questions-words.txt 上两个模型同一批 8,995 道题的准确率(自写 7.9%,gensim 42.1%),以及第三节自写模型三道类比题的前四名。
# 来源:原始脚本 x_eval3.py。原脚本从本机另一次训练的 small_meta.pkl 读词表,这里改成用和 skipgram.py 相同的三行重新算出词表(两者是同一份)。
# 运行:在 1.3-embedding 目录下先跑 skipgram.py 和 demos/sec5_gensim_w2v.py,再 python demos/sec5_eval_questions.py(需要联网下载 questions-words.txt,要有 curl)。
# 输出 x_eval3.json(各类别的题数和答对数)。
import sys,pickle,json,subprocess
from collections import Counter
import numpy as np
from gensim.models import Word2Vec
W=np.load("article_W.npy")
vocab = [w for w, c in Counter(open("text8").read().split()[:2_000_000]).most_common() if c >= 5]   # 和 skipgram.py 同样的词表
w2i={w:i for i,w in enumerate(vocab)}
Wn=W/np.linalg.norm(W,axis=1,keepdims=True); g=Word2Vec.load("w2v_sg.model").wv
txt=subprocess.check_output(["curl","-sL","-m","30","https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt"]).decode()
sec=None; Q={}
for ln in txt.split("\n"):
    if ln.startswith(":"): sec=ln[2:].strip(); Q[sec]=[]
    elif ln.strip(): Q[sec].append(ln.lower().split())
def small(a,b,c,d):
    v=Wn[w2i[b]]-Wn[w2i[a]]+Wn[w2i[c]]; v/=np.linalg.norm(v); s=Wn@v
    for x in (a,b,c): s[w2i[x]]=-9
    return vocab[int(np.argmax(s))]==d
per={}; T=S=G=0; Tall=0
for sec,qs in Q.items():
    n=s_=g_=0
    for a,b,c,d in qs:
        Tall+=1
        if all(x in w2i and x in g for x in (a,b,c,d)):
            n+=1; s_+=small(a,b,c,d); g_+=g.most_similar(positive=[b,c],negative=[a],topn=1)[0][0]==d
    per[sec]=(n,s_,g_); T+=n; S+=s_; G+=g_
json.dump(dict(per=per,T=T,S=S,G=G),open("x_eval3.json","w"))
print("总题",Tall,"同批",T,"自写(文章脚本)",S,round(100*S/T,1),"% gensim",G,round(100*G/T,1),"%")
def sm(a,b,c,k=4):
    v=Wn[w2i[b]]-Wn[w2i[a]]+Wn[w2i[c]]; v/=np.linalg.norm(v); s=Wn@v
    for x in (a,b,c): s[w2i[x]]=-9
    return [vocab[j] for j in np.argsort(-s)[:k]]
for a,b,c in [("man","king","woman"),("france","paris","italy"),("walk","walked","run")]: print(a,b,c,sm(a,b,c))
