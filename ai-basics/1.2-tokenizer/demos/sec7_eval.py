# 对应文章:第七节对照实验的表(每个 token 平均几个字节)。
# 来源:原始脚本 x5e.py,只改了 import 路径。
# 运行:先跑 demos/sec7_train.py A 和 B,再 PYTHONPATH=. python demos/sec7_eval.py
# 输入:M5_A.pkl、M5_B.pkl、flores200_dataset/devtest/。输出 x5.json(画图用)。
import sys,json,pickle
from bpe2 import *
MA=pickle.load(open("M5_A.pkl","rb")); MB=pickle.load(open("M5_B.pkl","rb"))
D="flores200_dataset/devtest/"
langs=[("英语","eng_Latn",1),("俄语","rus_Cyrl",1),("中文","zho_Hans",1),("印地语","hin_Deva",1),("泰语","tha_Thai",1),("阿拉伯语","arb_Arab",1),("法语(训练时没见过)","fra_Latn",0),("日语(训练时没见过)","jpn_Jpan",0)]
res={}
print("%-20s %8s | %8s %6s | %8s %6s | 比值"%("语言","字节","仅英语","B/tok","六语言","B/tok"))
for zh,c,seen in langs:
    L=[l for l in open(D+c+".devtest",encoding="utf-8").read().split("\n") if l.strip()][:300]
    txt="\n".join(L); nb=len(txt.encode())
    a=len(encode(txt,MA)); b=len(encode(txt,MB))
    res[c]=dict(zh=zh,bytes=nb,A=a,B=b,seen=seen)
    print("%-20s %8d | %8d %6.2f | %8d %6.2f | %.2f"%(zh,nb,a,nb/a,b,nb/b,a/b))
json.dump(res,open("x5.json","w"),ensure_ascii=False)
