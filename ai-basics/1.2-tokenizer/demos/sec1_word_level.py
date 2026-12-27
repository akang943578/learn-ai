# 对应文章:第一节「方案 B:一个单词一个编号」的统计,第一节图里三种切法的序列长度,第八节嵌入矩阵大小表。
# 来源:原始脚本 x7.py,只改了数据路径(改成当前目录)。
# 运行:在 1.2-tokenizer 目录下先 bash get_data.sh,再跑 demos/sec3_shakespeare_bpe.py 生成 M2000.pkl,
#       然后 PYTHONPATH=. python demos/sec1_word_level.py
# 输入:input.txt、M2000.pkl。输出 x7.json(画图用)。
import sys,json,pickle,collections,re as _re
from bpe2 import *
text=open("input.txt").read(); cut=int(len(text)*0.9); tr,te=text[:cut],text[cut:]
W=_re.compile(r"\w+|[^\w\s]")
wt,we=W.findall(tr),W.findall(te)
c=collections.Counter(wt); vocab=set(c)
oov=[w for w in we if w not in vocab]
print("词级: 训练集",len(wt),"个词元,不同的",len(vocab),"测试集",len(we),"个词元")
print("  测试集中词表里没有的词元:",len(oov),"占",round(100*len(oov)/len(we),2),"%,不同的未见词",len(set(oov)))
print("  例子:",sorted(set(oov),key=lambda w:-len(w))[:3], list(dict.fromkeys(oov))[:12])
for k in (1000,5000,10000):
    top=set(w for w,_ in c.most_common(k)); miss=sum(w not in top for w in we); print("  只保留最常见",k,"个词时,测试集未见占",round(100*miss/len(we),2),"%")
once=sum(1 for w,n in c.items() if n==1); print("  训练集只出现 1 次的词:",once,"占词表",round(100*once/len(vocab),1),"%")
M=pickle.load(open("M2000.pkl","rb"))
a=encode(te,M); print("BPE(2000 次合并,词表 2256): 测试集",len(a),"token,不会有未知词")
print("每 1000 个字符需要的 token 数: 字符级 1000, 词级",round(1000*len(we)/len(te),1),", BPE2000",round(1000*len(a)/len(te),1))
json.dump(dict(train_words=len(wt),vocab=len(vocab),test_words=len(we),oov=len(oov),oov_types=len(set(oov)),test_chars=len(te),bpe_test=len(a),once=once),open("x7.json","w"))
print()
print("== 嵌入矩阵大小 (词表 x 维度)")
for n,v in [("字符级(1.1)",65),("莎士比亚 BPE",2256),("gpt2",50257),("cl100k_base",100277),("o200k_base",200019)]:
    print("%-14s 词表 %7d  d=768: %6.1f M 参数   d=4096: %7.1f M 参数"%(n,v,v*768/1e6,v*4096/1e6))
