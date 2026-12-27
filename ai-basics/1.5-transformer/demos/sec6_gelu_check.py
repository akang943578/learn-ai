# 对应文章:第六节「GELU 用的是哪一种」和对账一的分数范围、概率最大差。
# 来源:原始脚本 extra.py。改动:删掉一行加本机路径的 sys.path;散点数据 d_scatter.pt 改为写到当前目录。计算没改。
# 运行:在 1.5-transformer 目录下 PYTHONPATH=. python demos/sec6_gelu_check.py
# 输入:Hugging Face 的 gpt2;需要 tiktoken、transformers、safetensors。输出:屏幕打印,另写 extra.json、d_scatter.pt(不提交)。
import sys, json, torch, torch.nn.functional as F
import tiktoken
from transformers.activations import ACT2FN
from transformers import GPT2LMHeadModel
import gpt2_mini
from gpt2_mini import load_gpt2
enc = tiktoken.get_encoding("gpt2")
ids = torch.tensor([enc.encode("The cat sat on the mat because it was tired.")])
R = {}
z = torch.linspace(-6, 6, 10001)
R["gelu_new_vs_tanh"] = (ACT2FN["gelu_new"](z) - F.gelu(z, approximate="tanh")).abs().max().item()
R["gelu_new_vs_exact"] = (ACT2FN["gelu_new"](z) - F.gelu(z)).abs().max().item()
R["gelu_new_class"] = type(ACT2FN["gelu_new"]).__name__
m = load_gpt2(); sh = {}
m.blocks[0].attn.qkv.register_forward_hook(lambda mod, i, o: sh.__setitem__("qkv", tuple(o.shape)))
m.blocks[0].mlp.up.register_forward_hook(lambda mod, i, o: sh.__setitem__("mlp_up", tuple(o.shape)))
with torch.no_grad(): lg = m(ids)
R["shapes"] = sh
R["share_wte"] = "ln_f(x) @ wte.weight.T"
hf = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
with torch.no_grad(): lh = hf(ids).logits
R["logit_range"] = [lg.min().item(), lg.max().item()]
R["maxdiff"] = (lg - lh).abs().max().item()
R["maxprobdiff"] = (lg.softmax(-1) - lh.softmax(-1)).abs().max().item()
# 换成精确 GELU 会差多少
orig = F.gelu
for b in m.blocks:
    b.mlp.forward = (lambda s: (lambda x: s.down(F.gelu(s.up(x)))))(b.mlp)
with torch.no_grad(): le = m(ids)
R["exact_gelu_maxdiff_vs_hf"] = (le - lh).abs().max().item()
R["exact_gelu_top1_same"] = int((le.argmax(-1) == lh.argmax(-1)).sum())
idx = torch.randperm(lg.numel())[:20000]
torch.save({"mine": lg.flatten()[idx], "hf": lh.flatten()[idx], "diff": (lg - lh).flatten()}, "d_scatter.pt")
json.dump(R, open("extra.json", "w"), indent=1); print(json.dumps(R, indent=1))
