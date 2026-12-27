# 对应文章:第二节「在真实的 GPT-2 上看:每层只改一点」,第三节 γ、β 的真实取值、Pre-LN 对账、残差流长度。
# 来源:原始脚本 gpt2_resid.py,原样。
# 运行:在 1.5-transformer 目录下 python demos/sec2_gpt2_resid.py
# 输入:Hugging Face 的 gpt2(首次运行自动下载约 550 MB)。输出:屏幕打印,另写 gpt2_resid.json、gb_ln1.npy(作图用,不提交)。
import torch, json, numpy as np
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
torch.manual_seed(0)
tok = GPT2TokenizerFast.from_pretrained("gpt2")
m = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
s = "The cat sat on the mat because it was tired."
ids = tok(s, return_tensors="pt").input_ids
toks = [tok.decode([i]) for i in ids[0]]
IT = toks.index(" it")
cap = {}
def pre(name):
    def f(mod, args, kwargs): cap[name] = (args[0] if args else kwargs["hidden_states"]).detach().clone()
    return f
def post(name):
    def f(mod, args, kwargs, out): cap[name] = (out[0] if isinstance(out, tuple) else out).detach().clone()
    return f
H = []
for i, b in enumerate(m.transformer.h):
    H.append(b.register_forward_pre_hook(pre(f"in{i}"), with_kwargs=True))
    H.append(b.ln_1.register_forward_hook(post(f"ln1_{i}"), with_kwargs=True))
    H.append(b.attn.register_forward_pre_hook(pre(f"attnin{i}"), with_kwargs=True))
    H.append(b.attn.register_forward_hook(post(f"attn{i}"), with_kwargs=True))
    H.append(b.ln_2.register_forward_pre_hook(pre(f"ln2in{i}"), with_kwargs=True))
    H.append(b.ln_2.register_forward_hook(post(f"ln2_{i}"), with_kwargs=True))
    H.append(b.mlp.register_forward_hook(post(f"mlp{i}"), with_kwargs=True))
    H.append(b.register_forward_hook(post(f"out{i}"), with_kwargs=True))
with torch.no_grad():
    o = m(ids, output_hidden_states=True)
hs = o.hidden_states
R = {"tokens": toks, "IT": IT}
# --- Pre-LN 对账
d_ln1 = max((cap[f"attnin{i}"] - m.transformer.h[i].ln_1(cap[f"in{i}"])).abs().max().item() for i in range(12))
d_res1 = max((cap[f"ln2in{i}"] - (cap[f"in{i}"] + cap[f"attn{i}"])).abs().max().item() for i in range(12))
d_res2 = max((cap[f"out{i}"] - (cap[f"ln2in{i}"] + m.transformer.h[i].mlp(m.transformer.h[i].ln_2(cap[f"ln2in{i}"])))).abs().max().item() for i in range(12))
d_hs = max((hs[i] - cap[f"in{i}"]).abs().max().item() for i in range(12))
last = cap["out11"]
d_lnf = (m.transformer.ln_f(last) - hs[12]).abs().max().item()
d_raw12 = (last - hs[12]).abs().max().item()
# Post-LN 假设:LN(x + attn(x)) 与真实中间结果对比
b0 = m.transformer.h[0]
post_guess = b0.ln_1(cap["in0"] + cap["attn0"])
d_post = (post_guess - cap["ln2in0"]).abs().max().item()
R.update(d_ln1=d_ln1, d_res1=d_res1, d_res2=d_res2, d_hs=d_hs, d_lnf=d_lnf, d_raw12=d_raw12, d_post_guess=d_post)
# --- 每层对 it 的修改量
cos = torch.nn.functional.cosine_similarity
rows = []
for i in range(12):
    x = cap[f"in{i}"][0, IT]; a = cap[f"attn{i}"][0, IT]; x1 = cap[f"ln2in{i}"][0, IT]
    f = cap[f"mlp{i}"][0, IT]; x2 = cap[f"out{i}"][0, IT]
    rows.append(dict(layer=i, nx=x.norm().item(), na=a.norm().item(), ratio_a=(a.norm()/x.norm()).item(),
        cos_a=cos(x, x1, dim=0).item(), nx1=x1.norm().item(), nf=f.norm().item(), ratio_f=(f.norm()/x1.norm()).item(),
        cos_f=cos(x1, x2, dim=0).item(), nx2=x2.norm().item(), cos_layer=cos(x, x2, dim=0).item(),
        n_ln1=cap[f"attnin{i}"][0, IT].norm().item(), n_ln2=cap[f"ln2_{i}"][0, IT].norm().item()))
R["it_rows"] = rows
R["cos_in0_out11"] = cos(cap["in0"][0, IT], last[0, IT], dim=0).item()
R["n_lnf_it"] = hs[12][0, IT].norm().item()
# --- 所有 token 平均范数(去掉第 0 个 token 另算)
R["stream_norm_mean_excl0"] = [cap[f"in{i}"][0, 1:].norm(dim=-1).mean().item() for i in range(12)] + [last[0, 1:].norm(dim=-1).mean().item()]
R["stream_norm_tok0"] = [cap[f"in{i}"][0, 0].norm().item() for i in range(12)] + [last[0, 0].norm().item()]
R["ln1_norm_mean_excl0"] = [cap[f"attnin{i}"][0, 1:].norm(dim=-1).mean().item() for i in range(12)]
R["ln1_norm_tok0"] = [cap[f"attnin{i}"][0, 0].norm().item() for i in range(12)]
# 纯归一化(不乘 gamma)的范数
import torch.nn.functional as F
R["pure_norm_it_l5"] = F.layer_norm(cap["in5"][0, IT], (768,), eps=1e-5).norm().item()
R["it_std_in"] = [cap[f"in{i}"][0, IT].std(unbiased=False).item() for i in range(12)]
R["it_std_ln1"] = [cap[f"attnin{i}"][0, IT].std(unbiased=False).item() for i in range(12)]
# --- gamma beta 统计
st = {}
for i in [0, 5, 11]:
    for nm in ["ln_1", "ln_2"]:
        ln = getattr(m.transformer.h[i], nm)
        g, bb = ln.weight.detach(), ln.bias.detach()
        st[f"{nm}_L{i}"] = dict(g_mean=g.mean().item(), g_min=g.min().item(), g_max=g.max().item(), g_med=g.median().item(),
            b_mean=bb.mean().item(), b_min=bb.min().item(), b_max=bb.max().item(), g_neg=(g < 0).sum().item(), g_gt1=(g.abs() > 1).sum().item())
g, bb = m.transformer.ln_f.weight.detach(), m.transformer.ln_f.bias.detach()
st["ln_f"] = dict(g_mean=g.mean().item(), g_min=g.min().item(), g_max=g.max().item(), g_med=g.median().item(), b_mean=bb.mean().item(), b_min=bb.min().item(), b_max=bb.max().item())
st["ln1_gmean_by_layer"] = [m.transformer.h[i].ln_1.weight.mean().item() for i in range(12)]
st["ln2_gmean_by_layer"] = [m.transformer.h[i].ln_2.weight.mean().item() for i in range(12)]
R["gb"] = st
np.save("gb_ln1.npy", np.stack([m.transformer.h[i].ln_1.weight.detach().numpy() for i in [0, 5, 11]] + [m.transformer.h[i].ln_1.bias.detach().numpy() for i in [0, 5, 11]]))
json.dump(R, open("gpt2_resid.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in R.items() if k not in ("it_rows", "gb")}, indent=0, ensure_ascii=False))
for r in rows: print({k: round(v, 3) for k, v in r.items()})
for k, v in st.items(): print(k, v if isinstance(v, list) else {a: round(b, 3) for a, b in v.items()})
