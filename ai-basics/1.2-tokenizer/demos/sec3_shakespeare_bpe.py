# 对应文章:第三节「真的拿一份语料训练」,词表大小与 token 数的表。
# 来源:原始脚本 x3.py,只改了数据路径(改成当前目录)。
# 运行:在 1.2-tokenizer 目录下先 bash get_data.sh,再 PYTHONPATH=. python demos/sec3_shakespeare_bpe.py
# 输入:input.txt。训练 2000 次合并约 85 秒,整个脚本约 2 分钟。输出 M2000.pkl、x3.json。
import sys,time,json,pickle
from bpe2 import *
text=open("input.txt").read(); cut=int(len(text)*0.9); tr,te=text[:cut],text[cut:]
nb_tr,nb_te=len(tr.encode()),len(te.encode())
t0=time.time(); M=train(tr,256+2000); print("train 2000 merges",round(time.time()-t0,1),"s",flush=True)
pickle.dump(M,open("M2000.pkl","wb"))
order=sorted(M.items(),key=lambda kv:kv[1])
res=[]
for nm in [0,50,100,250,500,1000,2000]:
    m=dict(order[:nm])
    t0=time.time(); a=encode(tr,m); b=encode(te,m)
    res.append(dict(merges=nm,vocab=256+nm,train_tokens=len(a),test_tokens=len(b),train_bytes_per_tok=nb_tr/len(a),test_bytes_per_tok=nb_te/len(b)))
    print(res[-1],round(time.time()-t0,1),"s",flush=True)
json.dump(dict(res=res,nb_tr=nb_tr,nb_te=nb_te,chars_tr=len(tr),chars_te=len(te)),open("x3.json","w"))
