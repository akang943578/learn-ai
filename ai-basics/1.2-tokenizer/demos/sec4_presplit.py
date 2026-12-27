# 对应文章:第四节「不做预切分 44 / 300,做预切分 4 / 300」。
# 来源:原始脚本 x6.py,只改了数据路径(改成当前目录)。
# 运行:在 1.2-tokenizer 目录下先 bash get_data.sh,再 PYTHONPATH=. python demos/sec4_presplit.py
# 输入:input.txt。约 1 分钟。
import sys
import bpe as plain, bpe2 as rx
text=open("input.txt").read()[:150000]
NM=300
Mp=plain.train(text,256+NM)
Mr=rx.train(text,256+NM)
def toks(M,V): return [V[i].decode("utf-8",errors="replace") for i in sorted(M.values())]
Vp={i:bytes([i]) for i in range(256)}
for (a,b),i in Mp.items(): Vp[i]=Vp[a]+Vp[b]
Vr=rx.vocab_of(Mr)
tp=toks(Mp,Vp); tr=toks(Mr,Vr)
import re as _re
cross=lambda t: bool(_re.search(r"[A-Za-z]",t)) and bool(_re.search(r"[^A-Za-z ]",t)) 
print("无预切分 跨词块的合并(含字母和标点/换行):",sum(cross(t) for t in tp),"/",NM)
print("有预切分 同类统计:",sum(cross(t) for t in tr),"/",NM)
print("无预切分 例子:",[t for t in tp if cross(t)][:14])
print("有预切分 例子:",[t for t in tr if cross(t)][:14])
te=open("input.txt").read()[1000000:1100000]
a=plain.encode(te,Mp); b=rx.encode(te,Mr)
print("测试 token 数 无预切分",len(a),"有预切分",len(b),"字节",len(te.encode()))
for w in ["dog.","dog,","dog!","dog?"]:
    print(repr(w),"无预切分",[Vp[i].decode() for i in plain.encode(w,Mp)],"有预切分",[Vr[i].decode() for i in rx.encode(w,Mr)])
