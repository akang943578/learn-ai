# 对应文章:第五节「做法:再查一张表,然后相加」的 cat 前 3 维表、位置向量长度;位置表置零后狗咬人两句的分数(63.30、66.65)。
# 来源:原始脚本 c_exp2.py。改动:删掉一行加本机包路径的 sys.path。计算没改。
# 运行:在 1.5-transformer 目录下 python demos/sec5_extra.py
# 输入:Hugging Face 的 gpt2;需要 tiktoken、transformers。输出:屏幕打印,另写 c_exp2.json(不提交)。
# 补充:cat 在位置 1 的真实前 3 维;wpe 最后一个位置;wpe 置零后两句话对比
import sys, json, torch
import tiktoken
from transformers import GPT2LMHeadModel
enc = tiktoken.get_encoding("gpt2")
m = GPT2LMHeadModel.from_pretrained("gpt2").eval()
wte = m.transformer.wte.weight.detach(); wpe = m.transformer.wpe.weight.detach()
ids = enc.encode("The cat sat on the mat because it was tired.")
R = {"cat_id": ids[1], "wte_cat3": wte[ids[1], :3].tolist(), "wpe1_3": wpe[1, :3].tolist(), "sum3": (wte[ids[1], :3] + wpe[1, :3]).tolist()}
R["norm_wte_cat"] = wte[ids[1]].norm().item(); R["norm_wpe1"] = wpe[1].norm().item()
R["norm_wpe1023"] = wpe[1023].norm().item(); R["norm_wpe1022"] = wpe[1022].norm().item()
def logp(s):
    t = torch.tensor([[enc.encode("\n")[0]] + enc.encode(s)])
    with torch.no_grad(): lg = m(t).logits[0, :-1].log_softmax(-1)
    return lg.gather(1, t[0, 1:, None]).sum().item()
m.transformer.wpe.weight.data.zero_()
for s in ["The dog bit the man.", "The man bit the dog."]: R["zero_lp:" + s] = logp(s)
json.dump(R, open("c_exp2.json", "w"), indent=1)
print(R)
