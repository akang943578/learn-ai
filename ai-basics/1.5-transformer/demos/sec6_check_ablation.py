# 对应文章:第一节的形状和数据流表、第 6 步 top5;第六节对账一/对账二、消融实验、计时。
# 来源:原始脚本 run_all.py。改动:删掉一行加本机路径的 sys.path(改为从本目录 import gpt2_mini);结果文件改为写到当前目录。计算没改。
# 运行:在 1.5-transformer 目录下 PYTHONPATH=. python demos/sec6_check_ablation.py
# 输入:Hugging Face 的 gpt2;需要 tiktoken、transformers、safetensors。输出:屏幕打印,另写 results.json(不提交)。计时数字和机器有关。
import sys, json, time, statistics, torch, torch.nn as nn
import tiktoken
from transformers import GPT2LMHeadModel
from gpt2_mini import load_gpt2
torch.manual_seed(0); torch.set_num_threads(2)
enc = tiktoken.get_encoding("gpt2")
R = {}
m = load_gpt2()
hf = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
s = "The cat sat on the mat because it was tired."
ids = torch.tensor([enc.encode(s)])
R["T"] = ids.shape[1]; R["tokens"] = [enc.decode([i]) for i in ids[0].tolist()]

# 1. 形状(hook)
shapes = []
def hk(name):
    def f(mod, inp, out): shapes.append((name, tuple(inp[0].shape), tuple(out.shape)))
    return f
hs = [m.wte.register_forward_hook(hk("wte")), m.wpe.register_forward_hook(hk("wpe"))]
b0 = m.blocks[0]
for n in ["ln1", "attn", "ln2", "mlp"]:
    hs.append(getattr(b0, n).register_forward_hook(hk("block0." + n)))
hs.append(b0.mlp.up.register_forward_hook(hk("block0.mlp.up")))
hs.append(b0.mlp.down.register_forward_hook(hk("block0.mlp.down")))
hs.append(b0.register_forward_hook(hk("block0")))
hs.append(m.blocks[11].register_forward_hook(hk("block11")))
hs.append(m.ln_f.register_forward_hook(hk("ln_f")))
with torch.no_grad(): lg = m(ids)
for h in hs: h.remove()
R["shapes"] = shapes; R["logits_shape"] = tuple(lg.shape)
p = torch.softmax(lg[0, -1], -1); top = p.topk(5)
R["top5_last"] = [(enc.decode([i]), round(v, 4)) for v, i in zip(top.values.tolist(), top.indices.tolist())]

# 2. 参数个数
cnt = lambda mod: sum(x.numel() for x in mod.parameters())
R["params"] = {"total": cnt(m), "wte": cnt(m.wte), "wpe": cnt(m.wpe), "ln1": cnt(b0.ln1),
               "attn": cnt(b0.attn), "ln2": cnt(b0.ln2), "mlp": cnt(b0.mlp),
               "mlp_up": cnt(b0.mlp.up), "mlp_down": cnt(b0.mlp.down),
               "block": cnt(b0), "blocks12": cnt(m.blocks), "ln_f": cnt(m.ln_f),
               "hf_total": sum(x.numel() for x in hf.parameters())}

# 3. 对账
with torch.no_grad(): lh = hf(ids).logits
R["maxdiff"] = (lg - lh).abs().max().item()
R["top1_same"] = int((lg.argmax(-1) == lh.argmax(-1)).sum()), R["T"]
R["next_mine"] = enc.decode([lg[0, -1].argmax().item()]); R["next_hf"] = enc.decode([lh[0, -1].argmax().item()])
x = ids.clone()
with torch.no_grad():
    for _ in range(20):
        x = torch.cat([x, m(x)[:, -1].argmax(-1, keepdim=True)], 1)
    g = hf.generate(ids, max_new_tokens=20, do_sample=False, pad_token_id=50256)
R["gen_same"] = int((x[0, 11:] == g[0, 11:]).sum())
R["gen_text"] = enc.decode(x[0].tolist()); R["gen_hf"] = enc.decode(g[0].tolist())
R["gen_tokens"] = [enc.decode([i]) for i in x[0, 11:].tolist()]

# 4. 消融
text = ("The history of the printing press begins in the fifteenth century. Johannes Gutenberg, "
        "a goldsmith from Mainz, developed a system of movable metal type that made it possible "
        "to produce books much faster than copying them by hand. Within a few decades, printing "
        "shops had opened in many European cities, and the price of books fell sharply. More "
        "people learned to read, and new ideas spread across the continent.")
t = torch.tensor([enc.encode(text)]); R["abl_T"] = t.shape[1]
def ce(model):
    with torch.no_grad(): out = model(t)
    return nn.functional.cross_entropy(out[0, :-1], t[0, 1:]).item()
class Zero(nn.Module):
    def forward(s, x): return torch.zeros_like(x)
abl = {}
abl["完整模型"] = ce(m)
mm = load_gpt2(); mm.wpe.weight.data.zero_(); abl["去掉位置向量"] = ce(mm)
mm = load_gpt2()
for b in mm.blocks: b.mlp = Zero()
abl["去掉所有前馈层"] = ce(mm)
mm = load_gpt2()
for b in mm.blocks: b.attn = Zero()
abl["去掉所有注意力"] = ce(mm)
mm = load_gpt2(); mm.ln_f = nn.Identity(); abl["去掉 ln_f"] = ce(mm)
mm = load_gpt2()
for b in mm.blocks: b.ln1 = nn.Identity(); b.ln2 = nn.Identity()
abl["去掉块内 LN(ln1、ln2)"] = ce(mm)
mm = load_gpt2(); mm.blocks = mm.blocks[:6]; abl["只保留前 6 层"] = ce(mm)
R["ablation"] = abl
with torch.no_grad(): R["ce_hf"] = hf(t, labels=t).loss.item()

# 5. 计时
def bench(f, inp, n=15):
    with torch.no_grad():
        for _ in range(3): f(inp)
        ts = []
        for _ in range(n):
            a = time.perf_counter(); f(inp); ts.append(time.perf_counter() - a)
    return statistics.median(ts) * 1000
long = torch.randint(0, 50257, (1, 256))
R["time_ms"] = {"mine_T11": bench(m, ids), "hf_T11": bench(lambda z: hf(z).logits, ids),
                "mine_T256": bench(m, long), "hf_T256": bench(lambda z: hf(z).logits, long)}
json.dump(R, open("results.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(R, ensure_ascii=False, indent=1))
