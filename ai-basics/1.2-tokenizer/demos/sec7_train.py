# 对应文章:第七节对照实验的训练部分,A 只用英语,B 用 6 种语言,各 1000 次合并。
# 来源:原始脚本 x5.py,只改了 import 路径。
# 运行:在 1.2-tokenizer 目录下先 bash get_data.sh,再
#       PYTHONPATH=. python demos/sec7_train.py A
#       PYTHONPATH=. python demos/sec7_train.py B
# 输入:flores200_dataset/dev/。各约十几秒。输出 M5_A.pkl、M5_B.pkl,给 sec7_eval.py 用。
import sys,json,pickle
from bpe2 import *
which=sys.argv[1]; NM=1000
D="flores200_dataset/dev/"
def lines(code,n=None):
    L=[l for l in open(D+code+".dev",encoding="utf-8").read().split("\n") if l.strip()]
    return L[:n] if n else L
if which=="A":
    corpus="\n".join(lines("eng_Latn"))                      # 只用英语,全部 997 句
else:
    langs=["eng_Latn","rus_Cyrl","zho_Hans","hin_Deva","tha_Thai","arb_Arab"]
    corpus="\n".join("\n".join(lines(c,166)) for c in langs) # 6 种语言各取 166 句
print(which,"train chars",len(corpus),"bytes",len(corpus.encode()),flush=True)
M=train(corpus,256+NM); pickle.dump(M,open("M5_%s.pkl"%which,"wb")); print("done",flush=True)
