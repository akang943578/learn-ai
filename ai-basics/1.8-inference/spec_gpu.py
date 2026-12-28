# 对应文章:第五节 5.1 小节,GPU 上的贪心投机解码(大模型 + 草稿)。
# 来源:写文章时的补充脚本(在 Colab T4 上运行),由 spec.py 改写成 GPU 版。
# 运行:python spec_gpu.py [大模型] [草稿] [提示词编号] [k],如 gpt2-large distilgpt2 1 4
# 输入:默认 gpt2 + distilgpt2,float16;需要 GPU(没有时退回 CPU);几分钟。
import sys, time, statistics
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache
dev = "cuda" if torch.cuda.is_available() else "cpu"
BIG = sys.argv[1] if len(sys.argv) > 1 else "gpt2"
DR = sys.argv[2] if len(sys.argv) > 2 else "distilbert/distilgpt2"
dt = torch.float16 if dev == "cuda" else torch.float32
sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
tok = AutoTokenizer.from_pretrained("gpt2")
load = lambda n: AutoModelForCausalLM.from_pretrained(
    n, dtype=dt).to(dev).eval()
big, draft = load(BIG), load(DR)
np_ = lambda m: sum(p.numel() for p in m.parameters())
print(f"设备 {dev} 精度 {str(dt)[6:]}")
print(f"大模型 {BIG} 参数 {np_(big):,}")
print(f"草稿 {DR} 参数 {np_(draft):,}")
PROMPTS = ["The history of the city of London begins",
           "In machine learning, a neural network is",
           "Once upon a time, there was a little girl who"]
NEW = 100
T = lambda a: torch.tensor([a], device=dev)


def cut(c, n):
    # 缓存截到 n 个 token;新版 transformers 的 crop 只收负数(删几个)
    d = c.get_seq_length() - n
    if d > 0: c.crop(-d)


@torch.no_grad()
def greedy(model, ids):
    ids = list(ids); n0 = len(ids); c = DynamicCache(); calls = 0
    while len(ids) - n0 < NEW:
        x = T(ids[c.get_seq_length():])
        o = model(input_ids=x, past_key_values=c, use_cache=True)
        calls += 1; ids.append(int(o.logits[0, -1].argmax()))
    return ids[n0:], calls


@torch.no_grad()
def spec(ids, k):
    ids = list(ids); n0 = len(ids)
    bc, dc = DynamicCache(), DynamicCache()
    calls = pr = ac = 0
    while len(ids) - n0 < NEW:
        guess = []
        for _ in range(k):
            x = T((ids + guess)[dc.get_seq_length():])
            o = draft(input_ids=x, past_key_values=dc, use_cache=True)
            guess.append(int(o.logits[0, -1].argmax()))
        L = len(ids)
        x = T((ids + guess)[bc.get_seq_length():])
        lg = big(input_ids=x, past_key_values=bc,
                 use_cache=True).logits[0]
        g = lg[-(k + 1):].argmax(-1).tolist()
        calls += 1
        n = 0
        while n < k and guess[n] == g[n]: n += 1
        ids += guess[:n] + [g[n]]
        pr += k; ac += n
        cut(bc, L + n); cut(dc, L + n)
    return ids[n0:n0 + NEW], calls, pr, ac


def med(f, *a, rep=3):
    ts = []
    for _ in range(rep):
        sync(); t = time.perf_counter(); r = f(*a); sync()
        ts.append(time.perf_counter() - t)
    return r, statistics.median(ts)


greedy(big, tok("Hello").input_ids)          # 预热
spec(tok("Hello").input_ids, 2)
PI = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 1, 2]
KS = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [2, 4, 6]
for pi, p in enumerate(PROMPTS):
    if pi not in PI: continue
    ids = tok(p).input_ids
    (ref, c0), t0 = med(greedy, big, ids)
    print(f"\n提示词{pi} {p[:30]!r}")
    print(f"  普通贪心: 前向 {c0} 次, {t0:.2f}s")
    for k in KS:
        (o, c, pr, ac), t = med(spec, ids, k)
        print(f"  k={k}: 相同 {o == ref}, 前向 {c} 次,"
              f" 接受率 {ac/pr:.3f}, {t:.2f}s,"
              f" 加速 {t0/t:.2f}x")
    x = T(ids)
    kw = dict(max_new_tokens=NEW, min_new_tokens=NEW,
              do_sample=False, pad_token_id=tok.eos_token_id)
    oa, ta = med(lambda: big.generate(x, assistant_model=draft, **kw))
    ob, tb = med(lambda: big.generate(x, **kw))
    sa = oa[0, len(ids):].tolist() == ref
    sb = ob[0, len(ids):].tolist() == ref
    print(f"  HF 带草稿: 相同 {sa}, {ta:.2f}s")
    print(f"  HF 不带草稿: 相同 {sb}, {tb:.2f}s")
