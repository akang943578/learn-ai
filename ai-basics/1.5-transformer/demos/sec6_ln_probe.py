# 对应文章:第六节消融里「去掉 ln_f」「去掉块内 LN」逐层记录向量长度、查 NaN 的原因。
# 来源:原始脚本 ln_probe.py。改动:删掉一行加本机路径的 sys.path。计算没改。
# 运行:在 1.5-transformer 目录下 PYTHONPATH=. python demos/sec6_ln_probe.py
# 输入:Hugging Face 的 gpt2;需要 tiktoken、safetensors。输出:屏幕打印,另写 ln_probe.json(不提交)。去掉块内 LN 那一项的 ce 打印为 nan,属正常(文章就是这个结果)。
import sys, json, torch, torch.nn as nn
import tiktoken
from gpt2_mini import load_gpt2
enc = tiktoken.get_encoding("gpt2")
text = ("The history of the printing press begins in the fifteenth century. Johannes Gutenberg, "
        "a goldsmith from Mainz, developed a system of movable metal type that made it possible "
        "to produce books much faster than copying them by hand. Within a few decades, printing "
        "shops had opened in many European cities, and the price of books fell sharply. More "
        "people learned to read, and new ideas spread across the continent.")
t = torch.tensor([enc.encode(text)])
R = {}
def run(m, tag):
    rows = []
    with torch.no_grad():
        x = m.wte(t) + m.wpe(torch.arange(t.shape[1]))
        rows.append(("emb", x.abs().max().item(), x.norm(dim=-1).mean().item()))
        for i, b in enumerate(m.blocks):
            x = b(x)
            rows.append((f"block{i}", x.abs().max().item(), x.norm(dim=-1).mean().item()))
        lg = m.ln_f(x) @ m.wte.weight.T
        ce = nn.functional.cross_entropy(lg[0, :-1], t[0, 1:]).item()
        R[tag] = {"rows": rows, "ce": ce, "logit_absmax": lg.abs().max().item(), "nan": bool(torch.isnan(lg).any())}
m = load_gpt2(); run(m, "full")
m = load_gpt2()
for b in m.blocks: b.ln1 = nn.Identity(); b.ln2 = nn.Identity()
run(m, "no_block_ln")
m = load_gpt2()
for b in m.blocks: b.ln1 = nn.Identity()
run(m, "no_ln1")
m = load_gpt2()
for b in m.blocks: b.ln2 = nn.Identity()
run(m, "no_ln2")
m = load_gpt2(); m.ln_f = nn.Identity(); run(m, "no_ln_f")
json.dump(R, open("ln_probe.json", "w"), indent=1)
for k, v in R.items():
    print(k, "ce", v["ce"], "nan", v["nan"], "logit_absmax", v["logit_absmax"])
    for r in v["rows"]: print("   ", r[0], "%.3g %.3g" % r[1:])
