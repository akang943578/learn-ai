# 对应文章:第七节「代码里是怎么写的」(GPT-2 第 4 层权重装进 MultiHead,最大差 1.3e-5)、第六节实验 A(改最后一个 token)、
#       第八节的统计(it->cat 大于 0.5 的头、第 4 层第 3 头各词对 cat 的权重、102 个头盯第一个词)、第九节单头计时表。
# 来源:原始脚本 extra.py。改动只有路径:去掉了把本机目录加进 sys.path 的那一行,GPT-2 改成从 Hugging Face 加载 "gpt2"。计算和打印没改。
# 运行:在 1.4-attention 目录下先 python demos/sec8_gpt2_attn.py,再 PYTHONPATH=. python demos/sec7_9_gpt2_checks.py。
# 输入:attn.npy、toks.json(由 sec8_gpt2_attn.py 生成)。会写 bench.json(计时结果,不提交)。计时和机器有关。
import torch, numpy as np, json, time, math
from attn_article import attention, MultiHead
from transformers import GPT2LMHeadModel
import tiktoken
torch.set_num_threads(2); torch.manual_seed(0)
m=GPT2LMHeadModel.from_pretrained("gpt2",attn_implementation="eager").eval()
enc=tiktoken.get_encoding("gpt2"); ids=torch.tensor([enc.encode("The cat sat on the mat because it was tired.")])
# 1) 把 GPT-2 第 4 层的权重装进自己写的 MultiHead,比较整层输出
blk=m.transformer.h[4].attn; cap={}
blk.register_forward_hook(lambda mod,inp,out:cap.update(i=inp[0].detach(),o=(out[0] if isinstance(out,tuple) else out).detach()))
with torch.no_grad(): m(ids)
mh=MultiHead(768,12)
with torch.no_grad():
    mh.qkv.weight.copy_(blk.c_attn.weight.T); mh.qkv.bias.copy_(blk.c_attn.bias)
    mh.out.weight.copy_(blk.c_proj.weight.T); mh.out.bias.copy_(blk.c_proj.bias)
    y,w=mh(cap["i"],causal=True)
print("1) 整层输出(12 个头+输出投影)与 GPT-2 对比 最大差",float((y-cap["o"]).abs().max()),"输出形状",tuple(y.shape),"权重形状",tuple(w.shape))
# 2) 因果性:改最后一个 token,前面位置的 logits 不变
ids2=ids.clone(); ids2[0,-1]=enc.encode(" banana")[0]
with torch.no_grad(): a=m(ids).logits; b=m(ids2).logits
print("2) 只改最后一个 token:前 10 个位置 logits 最大差",float((a[:,:-1]-b[:,:-1]).abs().max()),"| 最后一个位置的差",float((a[:,-1]-b[:,-1]).abs().max()))
# 3) 注意力统计
A=np.load("attn.npy"); toks=json.load(open("toks.json")); it=toks.index(" it"); cat=toks.index(" cat")
n=(A[:,:,it,cat]>0.5).sum(); print("3a) 144 个头里 it->cat 权重>0.5 的头有",int(n),"个;>0.3 的有",int((A[:,:,it,cat]>0.3).sum()),"个")
print("3b) 第 4 层第 3 个头,各 query 对 cat 的权重:",[(t,round(float(A[4,3,i,cat]),2)) for i,t in enumerate(toks) if i>=cat])
print("3c) 排除 query=第0个token 本身后,各层平均有多少权重给了第 0 个 token:",[round(float(A[l][:,1:,0].mean()),2) for l in range(12)])
print("3d) 144 个头里,在 query 1..10 上平均给第 0 个 token 超过 0.5 的头有",int((A[:,:,1:,0].mean(-1)>0.5).sum()),"个")
# 4) 计时
def bench(T,d=64,rep=3):
    Q=torch.randn(1,T,d);K=torch.randn(1,T,d);V=torch.randn(1,T,d); ts=[]
    for _ in range(rep+1):
        t=time.time(); attention(Q,K,V,True); ts.append(time.time()-t)
    return sorted(ts[1:])[len(ts[1:])//2]
res=[]
for T in [256,512,1024,2048,4096]:
    t=bench(T); res.append((T,t,T*T*4/1e6)); print("4) T=%d 单头 d=64  %.4f s  分数矩阵 %.1f MB"%(T,t,T*T*4/1e6))
json.dump(res,open("bench.json","w"))
print("   T 翻倍时间的倍数:",[round(res[i+1][1]/res[i][1],1) for i in range(len(res)-1)])
