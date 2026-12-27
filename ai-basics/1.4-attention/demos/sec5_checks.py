# 对应文章:第五节对照 F.scaled_dot_product_attention、第六节「注意力本身不知道词的位置」(随机向量打乱顺序)、
#       第二节「做法三」(第 4 层第 3 个头 it->cat 0.84)、第十节每层注意力参数 2,362,368。
# 来源:原始脚本 verify.py。改动只有路径:去掉了把本机目录加进 sys.path 的那一行;权重文件原来是本机路径,
#       这里改成用 huggingface_hub 下载 gpt2 的 model.safetensors(补了一行 import);GPT-2 从 Hugging Face 加载 "gpt2"。计算和打印没改。
# 运行:在 1.4-attention 目录下先 python demos/sec8_gpt2_attn.py,再 PYTHONPATH=. python demos/sec5_checks.py。
# 输入:attn.npy、toks.json(由 sec8_gpt2_attn.py 生成)。
import torch, numpy as np, json, math
import torch.nn.functional as F
from attn_article import attention, MultiHead
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download
torch.manual_seed(0)
# 1) 对照 PyTorch 官方实现
Q,K,V=[torch.randn(2,5,16) for _ in range(3)]
o,w=attention(Q,K,V,causal=True); ref=F.scaled_dot_product_attention(Q,K,V,is_causal=True)
print("1) 与 F.scaled_dot_product_attention 最大差",float((o-ref).abs().max()))
# 2) 玩具:改变顺序,输出同样改变顺序(注意力本身不知道位置)
X=torch.randn(1,6,8); o,_=attention(X,X,X); p=torch.randperm(6); o2,_=attention(X[:,p],X[:,p],X[:,p])
print("2) 打乱输入顺序后,输出只是同样被打乱:",bool(torch.allclose(o[:,p],o2,atol=1e-6)))
# 3) 用 GPT-2 第 4 层的真实权重,复现 it->cat 的注意力
sd=load_file(hf_hub_download("gpt2", "model.safetensors"))
pre="h.4." if "h.4.attn.c_attn.weight" in sd else "transformer.h.4."
print("   c_attn 形状",tuple(sd[pre+"attn.c_attn.weight"].shape),"c_proj",tuple(sd[pre+"attn.c_proj.weight"].shape))
A=np.load("attn.npy"); toks=json.load(open("toks.json"))
import tiktoken; enc=tiktoken.get_encoding("gpt2"); ids=torch.tensor(enc.encode("The cat sat on the mat because it was tired."))
wte=sd["wte.weight"]; wpe=sd["wpe.weight"]
# 需要第 4 层的输入:用 HF 模型取 hidden_states
from transformers import GPT2LMHeadModel
m=GPT2LMHeadModel.from_pretrained("gpt2",attn_implementation="eager").eval()
with torch.no_grad(): hs=m(ids[None],output_hidden_states=True).hidden_states[4][0]   # 第 4 层的输入
ln=F.layer_norm(hs,(768,),sd[pre+"ln_1.weight"],sd[pre+"ln_1.bias"],eps=1e-5)
W=sd[pre+"attn.c_attn.weight"]; b=sd[pre+"attn.c_attn.bias"]    # GPT-2 的 Conv1D:x @ W + b
qkv=ln@W+b; q,k,v=qkv.split(768,-1)
T=len(ids); h=3
qh=q.view(T,12,64).transpose(0,1)[h]; kh=k.view(T,12,64).transpose(0,1)[h]
_,w=attention(qh,kh,v.view(T,12,64).transpose(0,1)[h],causal=True)
print("3) 自己算的第4层第3头权重 与 HF 输出 最大差",float(np.abs(w.numpy()-A[4,3]).max()))
print("   it->cat",round(float(w[7,1]),3),"it->it",round(float(w[7,7]),3),"it->The",round(float(w[7,0]),3))
print("   it 这一行:",[(t,round(float(x),3)) for t,x in zip(toks,w[7])])
tot=sum(sd[pre+"attn."+n].numel() for n in ["c_attn.weight","c_attn.bias","c_proj.weight","c_proj.bias"]); print("4) 每层注意力参数",tot)
