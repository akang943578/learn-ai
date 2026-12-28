# 对应文章:第六节 6.4,知识蒸馏小实验(gpt2 当老师,6 层学生)。
# 来源:写文章时的补充脚本(在 Colab T4 上运行),原样。
# 运行:在 ai-basics/1.8-inference 下 python kd_gpu.py [步数] [batch] [每几步验证]
# 输入:gpt2 权重、input.txt;建议在 Colab T4 跑(约 5 分钟)。
import copy, math, os, sys, time, urllib.request
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 400
B = int(sys.argv[2]) if len(sys.argv) > 2 else 16
EVERY = int(sys.argv[3]) if len(sys.argv) > 3 else 100
L, LR, SEED, NVAL = 128, 5e-5, 0, 64
ALPHA, T = 0.5, 2.0
dev = "cuda" if torch.cuda.is_available() else "cpu"
URL = ("https://raw.githubusercontent.com/karpathy/char-rnn/"
       "master/data/tinyshakespeare/input.txt")
if not os.path.exists("input.txt"):
    urllib.request.urlretrieve(URL, "input.txt")
text = open("input.txt", encoding="utf-8").read()
tok = AutoTokenizer.from_pretrained("gpt2")
ids = torch.tensor(tok(text)["input_ids"])
n = int(len(ids) * 0.9)
tr, va = ids[:n], ids[n:]
print(f"device {dev}  tokens train {len(tr)} val {len(va)}")
if dev == "cuda":
    print("gpu", torch.cuda.get_device_name(0))

def val_batches():
    # 验证集切成不重叠的 128 长片段,取前 NVAL 段
    m = min(NVAL, (len(va) - 1) // L)
    x = torch.stack([va[i * L:(i + 1) * L] for i in range(m)])
    y = torch.stack([va[i * L + 1:(i + 1) * L + 1] for i in range(m)])
    return x, y

VX, VY = val_batches()

@torch.no_grad()
def ppl(model):
    model.eval()
    tot = 0.0
    for i in range(0, len(VX), B):
        x, y = VX[i:i + B].to(dev), VY[i:i + B].to(dev)
        lg = model(x, use_cache=False).logits.float()
        tot += F.cross_entropy(lg.reshape(-1, lg.size(-1)),
                               y.reshape(-1), reduction="sum").item()
    model.train()
    return math.exp(tot / VY.numel())

def kd_loss(s_logits, t_logits, y, alpha=ALPHA, temp=T):
    # 损失 = α·交叉熵(真实答案) + (1−α)·T²·KL(老师 ‖ 学生)
    V = s_logits.size(-1)
    s, t = s_logits.reshape(-1, V), t_logits.reshape(-1, V)
    ce = F.cross_entropy(s, y.reshape(-1))
    kl = F.kl_div(F.log_softmax(s / temp, -1),
                  F.log_softmax(t / temp, -1),
                  log_target=True, reduction="batchmean")
    return alpha * ce + (1 - alpha) * temp ** 2 * kl, ce, kl

def make_student(teacher):
    # 从老师 12 层里取第 0、2、4、6、8、10 层,得到 6 层学生
    st = copy.deepcopy(teacher).float()
    keep = list(range(0, 12, 2))
    st.transformer.h = torch.nn.ModuleList(
        [st.transformer.h[i] for i in keep])
    st.config.n_layer = len(keep)
    for j, blk in enumerate(st.transformer.h):
        blk.attn.layer_idx = j  # 重新编号,否则缓存下标越界
    return st

base = AutoModelForCausalLM.from_pretrained("gpt2").to(dev)
teacher = copy.deepcopy(base)
if dev == "cuda":
    teacher = teacher.half()
teacher.eval().requires_grad_(False)
print(f"teacher ppl {ppl(teacher):.2f}")

def run(name, use_kd):
    torch.manual_seed(SEED)
    st = make_student(base).to(dev)
    npar = sum(p.numel() for p in st.parameters())
    print(f"[{name}] params {npar:,}  step 0 ppl {ppl(st):.2f}")
    opt = torch.optim.AdamW(st.parameters(), lr=LR)
    g = torch.Generator().manual_seed(SEED)
    t0, hist = time.time(), []
    for step in range(1, STEPS + 1):
        ix = torch.randint(0, len(tr) - L - 1, (B,), generator=g)
        x = torch.stack([tr[i:i + L] for i in ix]).to(dev)
        y = torch.stack([tr[i + 1:i + L + 1] for i in ix]).to(dev)
        lg = st(x, use_cache=False).logits
        if use_kd:
            with torch.no_grad():
                tl = teacher(x, use_cache=False).logits.float()
            loss, ce, kl = kd_loss(lg, tl, y)
        else:
            loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)),
                                   y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % EVERY == 0 or step == STEPS:
            if dev == "cuda":
                torch.cuda.synchronize()
            el = time.time() - t0
            p = ppl(st)
            hist.append((step, p))
            print(f"[{name}] step {step:4d} loss {loss.item():.3f}"
                  f" ppl {p:.2f} {el / step * 1000:.0f} ms/step")
            t0 += time.time() - t0 - el  # 不把验证时间算进每步耗时
    return hist

hA = run("A ce", False)
hB = run("B kd", True)
print("final A", f"{hA[-1][1]:.2f}", "B", f"{hB[-1][1]:.2f}")
