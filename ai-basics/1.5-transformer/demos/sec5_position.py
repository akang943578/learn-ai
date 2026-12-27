# 对应文章:第五节位置编码:破坏实验(全 0/打乱/后移)、狗咬人、hidden_states[0] 对账(文中代码块摘自这里)、位置表结构、正弦编码、RoPE。
# 来源:原始脚本 c_exp.py。改动:删掉一行加本机包路径的 sys.path;结果文件从绝对路径改为写到当前目录。计算没改。
# 运行:在 1.5-transformer 目录下 python demos/sec5_position.py
# 输入:Hugging Face 的 gpt2;需要 tiktoken、transformers。输出:屏幕打印,另写 c_exp.json 和 4 个 .npy(不提交)。
# 第五节实验:GPT-2 的 wpe、正弦位置编码、RoPE
import sys, json, math, torch, numpy as np
import tiktoken
from transformers import GPT2LMHeadModel
torch.manual_seed(0)
enc = tiktoken.get_encoding("gpt2")
m = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
wte = m.transformer.wte.weight.detach(); wpe = m.transformer.wpe.weight.detach()
R = {}
R["wpe_shape"] = list(wpe.shape); R["wte_shape"] = list(wte.shape)

# 1. hidden_states[0] = wte[ids] + wpe[0..T-1]
ids = torch.tensor([enc.encode("The cat sat on the mat because it was tired.")])
T = ids.shape[1]
with torch.no_grad():
    out = m(ids, output_hidden_states=True)
h0 = out.hidden_states[0][0]
mine = wte[ids[0]] + wpe[:T]
R["T"] = T; R["h0_maxdiff"] = (h0 - mine).abs().max().item()
R["h0_vs_wte_only_maxdiff"] = (h0 - wte[ids[0]]).abs().max().item()

# 2. 交叉熵:正常 / wpe 全 0 / wpe 打乱
text = ("The history of the city goes back more than two thousand years. It was founded as a small fishing village "
        "on the banks of the river, and for many centuries most of its people lived by trade. In the middle ages the "
        "town grew rich from wool and cloth, and a large stone church was built in the main square. Today the old "
        "streets are full of shops and cafes, and every summer thousands of visitors come to see the castle and the harbour.")
tid = torch.tensor([enc.encode(text)]); R["ce_T"] = tid.shape[1]
orig = wpe.clone()
def ce():
    with torch.no_grad():
        return m(tid, labels=tid).loss.item()
R["ce_normal"] = ce()
m.transformer.wpe.weight.data.zero_(); R["ce_zero"] = ce()
g = torch.Generator().manual_seed(0)
perm = torch.randperm(1024, generator=g)
m.transformer.wpe.weight.data.copy_(orig[perm]); R["ce_shuffle"] = ce()
# 位置整体后移 500 位(只用 wpe[500..])
m.transformer.wpe.weight.data.copy_(orig); m.transformer.wpe.weight.data[:524] = orig[500:]; R["ce_shift500"] = ce()
m.transformer.wpe.weight.data.copy_(orig); R["ce_restore"] = ce()

# 3. 狗咬人 / 人咬狗:同一组词,不同顺序,整句对数概率
def logp(s):
    t = torch.tensor([[enc.encode("\n")[0]] + enc.encode(s)])
    with torch.no_grad():
        lg = m(t).logits[0, :-1].log_softmax(-1)
    return lg.gather(1, t[0, 1:, None]).sum().item(), sorted(t[0,1:].tolist())
for s in ["The dog bit the man.", "The man bit the dog."]:
    lp, toks = logp(s); R["lp:" + s] = lp; R["toks:" + s] = toks
# 下一个词预测:"The man bit the" vs "The dog bit the"
def top(s, k=3):
    t = torch.tensor([enc.encode(s)])
    with torch.no_grad():
        p = m(t).logits[0, -1].softmax(-1)
    v, i = p.topk(k); return [(enc.decode([a]), round(b, 4)) for a, b in zip(i.tolist(), v.tolist())]
R["next:The dog bit the"] = top("The dog bit the"); R["next:The man bit the"] = top("The man bit the")

# 4. wpe 结构
W = wpe.numpy(); Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
C = Wn @ Wn.T
adj = np.array([C[i, i + 1] for i in range(1023)])
R["adj_cos_mean"] = float(adj.mean()); R["adj_cos_min"] = float(adj.min()); R["adj_cos_argmin"] = int(adj.argmin())
R["adj_cos_0_1"] = float(C[0, 1]); R["adj_cos_1_2"] = float(C[1, 2]); R["adj_cos_100_101"] = float(C[100, 101])
dist = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
R["cos_by_dist"] = {d: float(np.mean([C[i, i + d] for i in range(1024 - d)])) for d in dist}
R["cos_by_dist_from1"] = {d: float(np.mean([C[i, i + d] for i in range(1, 1024 - d)])) for d in dist}
R["norm_pos0"] = float(np.linalg.norm(W[0])); R["norm_mean_1_1023"] = float(np.linalg.norm(W[1:], axis=1).mean())
R["cos_0_others_mean"] = float(C[0, 1:].mean())
np.save("wpe_cos.npy", C.astype(np.float32))
# 哪些维度随位置变化最大(标准差)
sd = W[:, :].std(0); top_dims = np.argsort(-sd)[:4]
R["wpe_top_std_dims"] = top_dims.tolist(); R["wpe_top_std"] = sd[top_dims].tolist()
R["wpe_std_median"] = float(np.median(sd))
# 对位置做傅里叶,看最强的周期
def period(col):
    x = W[1:, col] - W[1:, col].mean(); f = np.abs(np.fft.rfft(x)); k = f[1:].argmax() + 1
    return 1023 / k
R["periods_top_dims"] = [float(period(c)) for c in top_dims]
R["periods_dim0_3"] = [float(period(c)) for c in range(4)]
np.save("wpe_sel.npy", W[:, list(range(4)) + top_dims.tolist()].astype(np.float32))
# 用 PCA 看前两个主成分
Wc = W[1:] - W[1:].mean(0); U, S, Vt = np.linalg.svd(Wc, full_matrices=False)
R["pca_var_ratio_top3"] = (S[:3] ** 2 / (S ** 2).sum()).tolist()
np.save("wpe_pca.npy", (Wc @ Vt[:3].T).astype(np.float32))

# 5. 正弦位置编码
def sinpe(npos, d):
    P = np.zeros((npos, d))
    for pos in range(npos):
        for i in range(d // 2):
            a = pos / 10000 ** (2 * i / d)
            P[pos, 2 * i] = math.sin(a); P[pos, 2 * i + 1] = math.cos(a)
    return P
R["sin_d4"] = sinpe(3, 4).round(4).tolist()
P = sinpe(1024, 768); Pn = P / np.linalg.norm(P, axis=1, keepdims=True); Cs = Pn @ Pn.T
R["sin_cos_by_dist"] = {d: float(np.mean([Cs[i, i + d] for i in range(1024 - d)])) for d in dist}
R["sin_wavelength_i"] = {i: 2 * math.pi * 10000 ** (2 * i / 768) for i in [0, 1, 10, 100, 383]}
# PE(pos+k) 是 PE(pos) 的线性函数:同一个 2x2 旋转
k = 5; i = 3; w = 1 / 10000 ** (2 * i / 768)
Rk = np.array([[math.cos(k * w), math.sin(k * w)], [-math.sin(k * w), math.cos(k * w)]])
errs = [np.abs(Rk @ P[pos, 2*i:2*i+2] - P[pos + k, 2*i:2*i+2]).max() for pos in range(1000)]
R["sin_linear_maxerr"] = float(max(errs))

# 6. RoPE
def rope(x, pos, base=10000.0):
    d = x.shape[-1]; th = base ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
    a = pos * th; c, s = torch.cos(a), torch.sin(a)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    y = torch.empty_like(x); y[..., 0::2] = x1 * c - x2 * s; y[..., 1::2] = x1 * s + x2 * c
    return y
# 手算 2 维:q=(1,0),theta=1 时?用 θ 手工设为 30°
th = math.radians(30)
def rot2(v, ang): return [v[0]*math.cos(ang) - v[1]*math.sin(ang), v[0]*math.sin(ang) + v[1]*math.cos(ang)]
R["rope2_q_pos"] = {mm: [round(a, 4) for a in rot2([1, 0], mm * th)] for mm in [0, 1, 2, 3]}
q2, k2 = [1, 0], [0.6, 0.8]
R["rope2_dots"] = {f"{a},{b}": round(sum(x*y for x, y in zip(rot2(q2, a*th), rot2(k2, b*th))), 4) for a, b in [(0,0),(1,0),(3,2),(5,4),(2,3)]}
q = torch.randn(64, dtype=torch.float64); kk = torch.randn(64, dtype=torch.float64)
def dot(mm, nn): return (rope(q, mm) @ rope(kk, nn)).item()
pairs = [(3, 1), (10, 8), (100, 98), (3, 2), (1, 3)]
R["rope_dots"] = {f"{a},{b}": dot(a, b) for a, b in pairs}
R["rope_same_maxdiff"] = max(abs(dot(3, 1) - dot(10, 8)), abs(dot(3, 1) - dot(100, 98)))
R["raw_dot"] = (q @ kk).item()
R["rope_norm_change"] = abs(rope(q, 37).norm().item() - q.norm().item())
# 加法式位置编码(正弦)做对比:(q+p_m)·(k+p_n) 不只取决于差
Pt = torch.tensor(sinpe(200, 64))
def add_dot(mm, nn): return ((q + Pt[mm]) @ (kk + Pt[nn])).item()
R["add_dots"] = {f"{a},{b}": add_dot(a, b) for a, b in pairs}
# 点积随相对距离:q=k=全 1 和随机 100 对平均
ones = torch.ones(64, dtype=torch.float64)
rel = list(range(0, 1001))
R_ones = [(rope(ones, r) @ ones).item() for r in rel]
Q = torch.randn(2000, 64, dtype=torch.float64); K = Q + 0.0  # 相同方向
R_same = [(rope(Q, r) * K).sum(-1).mean().item() / 64 for r in rel]
np.save("rope_rel.npy", np.array([rel, R_ones, R_same]))
R["rope_ones_at"] = {r: R_ones[r] for r in [0, 1, 10, 50, 100, 500, 1000]}
R["rope_same_at"] = {r: R_same[r] for r in [0, 1, 10, 50, 100, 500, 1000]}
R["rope_theta_dims"] = [10000 ** (-2 * i / 64) for i in [0, 1, 16, 31]]
json.dump(R, open("c_exp.json", "w"), indent=1, ensure_ascii=False)
for k_, v in R.items(): print(k_, v)
