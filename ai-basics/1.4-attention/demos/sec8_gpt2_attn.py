# 对应文章:第八节「GPT-2 真实的注意力长什么样」(取出 144 个头读整句话时的注意力权重)。
# 来源:原始脚本 gpt2attn.py。改动只有路径:原来从本机目录加载 GPT-2、把 tiktoken 所在目录加进 sys.path,
#       这里改成从 Hugging Face 加载 "gpt2",tiktoken 用 pip 装的版本。计算和打印没改。
# 运行:在 1.4-attention 目录下 python demos/sec8_gpt2_attn.py。第一次会从 Hugging Face 下载 GPT-2(约 550 MB)。
# 输出:在当前目录写 attn.npy(12 层 × 12 头 × 11 × 11)和 toks.json,sec5_checks.py 和 sec7_9_gpt2_checks.py 要读它们。不提交。
import torch, numpy as np, json
import tiktoken
from transformers import GPT2LMHeadModel
m=GPT2LMHeadModel.from_pretrained("gpt2",attn_implementation="eager").eval()
enc=tiktoken.get_encoding("gpt2")
text="The cat sat on the mat because it was tired."
ids=enc.encode(text); toks=[enc.decode([i]) for i in ids]; print(len(ids),toks)
with torch.no_grad(): o=m(torch.tensor([ids]),output_attentions=True)
A=torch.stack([a[0] for a in o.attentions]).numpy()   # (12层,12头,T,T)
print("attn shape",A.shape,"每行和",A[3,5].sum(-1)[:4], "上三角最大(因果掩码)",float(np.triu(A[3,5],1).max()))
np.save("attn.npy",A); json.dump(toks,open("toks.json","w"))
it=toks.index(" it"); print("it 的位置",it)
# 每个头:it 对 cat 的注意力 vs 最大
cat=toks.index(" cat"); best=sorted([(float(A[l,h,it,cat]),l,h) for l in range(12) for h in range(12)],reverse=True)[:6]
print("it->cat 最大的头 (权重,层,头):",[(round(a,3),l,h) for a,l,h in best])
print("第 0 个 token 被注意的平均比例(各层平均):",[round(float(A[l][:,:,0].mean()),2) for l in range(12)])
