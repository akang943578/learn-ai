# 对应文章:第五节「近邻:意思相近的词聚在一起」,用 gensim 在完整 text8 上训练 100 维 skip-gram 作参照。
# 来源:原始脚本 w2v_gensim.py,原样。
# 运行:在 1.3-embedding 目录下先 bash get_data.sh text8,再 python demos/sec5_gensim_w2v.py
# 输入:text8。文章里在 2 核 CPU 上训练 551 秒。输出 w2v_sg.model(约 60 MB,后面几个 sec5 脚本要用)。
# gensim 用 2 个线程训练,线程调度不同结果就不同,重新训练的数字和文章不会逐位一致。
import time,sys
from gensim.models import Word2Vec
from gensim.models.word2vec import Text8Corpus
t=time.time()
sents=Text8Corpus("text8")
m=Word2Vec(sents,vector_size=100,window=5,min_count=5,sg=1,negative=5,epochs=5,workers=2,seed=1)
print("train sec",round(time.time()-t),"vocab",len(m.wv),flush=True)
m.save("w2v_sg.model")
for w in ["king","paris","good","one"]: print(w,[(a,round(b,3)) for a,b in m.wv.most_similar(w,topn=5)])
