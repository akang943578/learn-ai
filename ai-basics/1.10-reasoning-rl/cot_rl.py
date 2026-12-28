# 对应文章:第四节 4.1~4.6 小节,三位数加法:先写步骤还是直接答,RL 只按最终答案给分。
# 来源:写文章时的原始脚本,原样;GPT 类从 ../1.6-gpt-from-scratch/gpt_clean.py 复制(去掉 generate),自包含。
# 运行:python cot_rl.py(Colab T4 约 5 分钟;python cot_rl.py smoke 是几步的冒烟),写出 cot_result.json。
# 输入:无。
import sys, math, time, json, copy, random, torch, torch.nn as nn, torch.nn.functional as F

# ---------- 模型:复制自 1.6 的 gpt_clean.py ----------
class CausalSelfAttention(nn.Module):
    def __init__(self, d, h, T, p):
        super().__init__()
        self.h = h
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(p)
        self.register_buffer("mask", torch.tril(torch.ones(T, T)).view(1, 1, T, T))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=2)
        q, k, v = [t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v)]
        a = (q @ k.transpose(-2, -1)) / math.sqrt(D // self.h)
        a = a.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        a = self.drop(F.softmax(a, dim=-1))
        o = (a @ v).transpose(1, 2).reshape(B, T, D)
        return self.drop(self.out(o))

class Block(nn.Module):
    def __init__(self, d, h, T, p):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(d), CausalSelfAttention(d, h, T, p)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(p))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))

class GPT(nn.Module):
    def __init__(self, vocab, T=256, d=384, n_layer=6, n_head=6, p=0.2):
        super().__init__()
        self.T = T
        self.wte = nn.Embedding(vocab, d)
        self.wpe = nn.Embedding(T, d)
        self.drop = nn.Dropout(p)
        self.blocks = nn.ModuleList([Block(d, n_head, T, p) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.wte.weight
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
        x = self.drop(x)
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x)), None

# ---------- 数据:三位数加法,两种回答格式 ----------
CH = "0123456789+=,#\n"          # 15 个字符
stoi = {c: i for i, c in enumerate(CH)}
NL, HASH = stoi["\n"], stoi["#"]
P, R = 8, 32                     # 提示 "347+285=" 8 个字符,回答最多 32 个
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"

def enc(s): return [stoi[c] for c in s]
def dec(ids): return "".join(CH[i] for i in ids)

def direct(a, b): return f"#{a+b}\n"             # 直接答:# 后面就是答案
def steps(a, b):                                   # 先写步骤:从个位往上,逐位相加
    out, c = [], 0
    for i in range(3):
        x, y = a // 10**i % 10, b // 10**i % 10
        s = x + y + c
        out.append(f"{x}+{y}+1={s}" if c else f"{x}+{y}={s}")
        c = s // 10
    return ",".join(out) + f"#{a+b}\n"

def final_answer(text):
    """只看第一个换行之前、最后一个 # 之后的数字。没有 # 或没有换行就算错。"""
    if "\n" not in text: return None
    line = text.split("\n")[0]
    return line.rsplit("#", 1)[1] if "#" in line else None

def reward(text, a, b): return float(final_answer(text) == str(a + b))
def is_steps(text): return not text.startswith("#")
def resp_len(text): return text.index("\n") + 1 if "\n" in text else len(text)

def make_split(seed=0):
    allp = [(a, b) for a in range(100, 1000) for b in range(100, 1000)]
    random.Random(seed).shuffle(allp)
    return allp[:500], allp[500:]                   # 测试 / 训练用(互不重叠)

def sft_batch(ps, fmt, rng):
    """fmt 是写步骤的比例。返回输入、目标、掩码(只对回答算损失)。"""
    x = torch.full((len(ps), P + R), NL); m = torch.zeros(len(ps), P + R)
    for i, (a, b) in enumerate(ps):
        ans = steps(a, b) if rng.random() < fmt else direct(a, b)
        s = enc(f"{a}+{b}=" + ans)
        x[i, :len(s)] = torch.tensor(s); m[i, P:len(s)] = 1
    return x.to(DEV), m.to(DEV)

def sft_step(model, opt, ps, fmt, rng):
    x, m = sft_batch(ps, fmt, rng)
    logits, _ = model(x[:, :-1])
    lp = torch.log_softmax(logits, -1).gather(2, x[:, 1:, None])[..., 0]
    loss = -(lp * m[:, 1:]).sum() / m[:, 1:].sum()
    opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()

@torch.no_grad()
def generate(model, ps, temp=1.0, force=None, gen=None):
    """force=None 让模型自己选;'direct' 第一个字符强制 #;'steps' 第一个字符禁止 #。"""
    idx = torch.tensor([enc(f"{a}+{b}=") for a, b in ps], device=DEV)
    for t in range(R):
        lg = model(idx)[0][:, -1, :]
        if t == 0 and force == "direct":
            lg = torch.full_like(lg, -1e9); lg[:, HASH] = 0
        if t == 0 and force == "steps": lg[:, HASH] = -1e9
        if temp == 0: nxt = lg.argmax(-1, keepdim=True)
        else: nxt = torch.multinomial(F.softmax(lg / temp, -1), 1, generator=gen)
        idx = torch.cat([idx, nxt], 1)
    return idx

def texts(seq): return [dec(s[P:].tolist()) for s in seq]

@torch.no_grad()
def evaluate(model, ps):
    """贪心解码。返回总准确率、写步骤比例、平均长度、强制两种格式各自的准确率。"""
    model.eval(); r = {}
    for k, f in [("self", None), ("direct", "direct"), ("steps", "steps")]:
        tx = texts(generate(model, ps, 0, f))
        r[k] = sum(reward(t, a, b) for t, (a, b) in zip(tx, ps)) / len(ps)
        if f is None:
            r["ratio"] = sum(map(is_steps, tx)) / len(ps)
            r["len"] = sum(map(resp_len, tx)) / len(ps)
            ok = [(reward(t, a, b), is_steps(t)) for t, (a, b) in zip(tx, ps)]
            ns = sum(s for _, s in ok)
            r["acc_s"] = sum(o for o, s in ok if s) / max(1, ns)
            r["acc_d"] = sum(o for o, s in ok if not s) / max(1, len(ps) - ns)
    model.train(); return r

def new_model():
    return GPT(len(CH), T=P + R, d=192, n_layer=4, n_head=6, p=0.0).to(DEV)

# ---------- 阶段一:SFT 预热 ----------
def warmup(test, pool, fmt, target, seed=0):
    torch.manual_seed(seed); rng = random.Random(seed)
    m = new_model(); opt = torch.optim.AdamW(m.parameters(), 1e-3)
    t0, log = time.time(), []
    for step in range(1, 3001):
        sft_step(m, opt, rng.sample(pool, 64), fmt, rng)
        if step % 50 == 0 or SMOKE:
            e = evaluate(m, test); e["step"] = step; log.append(e)
            print(f"w{fmt} s{step:4d} acc {e['self']:.3f} st {e['ratio']:.2f}"
                  f" d {e['direct']:.2f} s {e['steps']:.2f}", flush=True)
            if e["self"] >= target or SMOKE: break
    return m, dict(log=log, steps=step, time=time.time() - t0)

# ---------- 阶段二:GRPO 式 RL,或继续 SFT 对照 ----------
B, G, STEPS, EVERY, LR = 32, 8, 200, 10, 1e-4
if SMOKE: STEPS, EVERY = 2, 1

def run(m0, test, pool, mode, fmt=0.5, seed=0):
    torch.manual_seed(seed); rng = random.Random(seed + 1)
    m = copy.deepcopy(m0); opt = torch.optim.AdamW(m.parameters(), LR)
    log, t0 = [], time.time()
    e = evaluate(m, test); e["step"] = 0; log.append(e)
    for step in range(1, STEPS + 1):
        ps = pool[(step - 1) * B: step * B]                 # 每步 32 道新题
        if mode == "sft":
            sft_step(m, opt, ps, fmt, rng); rec = {}
        else:
            # ---- 核心:每题采样 G 个、只按最终答案打分、组内比较 ----
            rep = [p for p in ps for _ in range(G)]
            seq = generate(m, rep, 1.0)
            tx = texts(seq)
            r = torch.tensor([reward(t, a, b) for t, (a, b) in zip(tx, rep)],
                             device=DEV).view(B, G)
            A = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-6)
            L = torch.tensor([resp_len(t) for t in tx], device=DEV)
            mask = (torch.arange(R, device=DEV)[None] < L[:, None]).float()
            lp = torch.log_softmax(m(seq[:, :-1])[0], -1)
            lp = lp.gather(2, seq[:, 1:, None])[..., 0][:, P - 1:]
            loss = -(A.view(-1, 1) * lp * mask).sum() / mask.sum()
            opt.zero_grad(); loss.backward(); opt.step()
            rec = dict(reward=r.mean().item(),
                       ratio=sum(map(is_steps, tx)) / len(tx),
                       len=L.float().mean().item(),
                       all0=(r.max(1).values == 0).float().mean().item(),
                       all1=(r.min(1).values == 1).float().mean().item())
        if step % EVERY == 0:
            e = evaluate(m, test); e["step"] = step; e["t"] = time.time() - t0
            e["train"] = rec; log.append(e)
            print(f"{mode} s{step:3d} acc {e['self']:.3f} st {e['ratio']:.2f}"
                  f" len {e['len']:.1f} rw {rec.get('reward', 0):.2f}", flush=True)
        elif rec:
            log.append(dict(step=step, train=rec))
    return m, dict(log=log, time=time.time() - t0)

DEMO_N = 8
def demo(m, test):
    q = test[:DEMO_N]
    g = torch.Generator(device=DEV).manual_seed(123)
    m.eval()
    out = dict(greedy=texts(generate(m, q, 0)),
               sample=texts(generate(m, q, 1.0, gen=g)))
    m.train(); return {k: [t.split("\n")[0] for t in v] for k, v in out.items()}

if __name__ == "__main__":
    print("device", DEV, torch.__version__)
    test, rest = make_split()
    if SMOKE: test = test[:16]
    pool_w, pool_rl = rest[:400000], rest[400000:]
    res = {"demo_q": [f"{a}+{b}" for a, b in test[:DEMO_N]],
           "ex_direct": direct(347, 285), "ex_steps": steps(347, 285)}
    # 设置 A:预热数据一半直接答、一半写步骤;设置 B:写步骤只占 10%
    for name, fmt, target in [("A", 0.5, 0.35), ("B", 0.1, 0.35)]:
        m0, w = warmup(test, pool_w, fmt, target)
        r = {"warm": w, "demo0": demo(m0, test)}
        for mode in (["rl", "sft"] if name == "A" else ["rl"]):
            m, r[mode] = run(m0, test, pool_rl, mode, fmt)
            r["demo_" + mode] = demo(m, test)
        res[name] = r
        print(f"done {name}", flush=True)
    s = json.dumps(res)
    open("cot_result.json", "w").write(s)
    print("@@JSON@@"); print(s); print("@@END@@")
