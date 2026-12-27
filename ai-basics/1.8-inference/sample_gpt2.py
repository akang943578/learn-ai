# 对应文章:第一节 1.3 小节(一次前向的实测)、第二节 2.2 小节(GPT-2 六种采样方法)。
# 来源:写文章时的原始脚本;只删了 os.environ["HF_HUB_OFFLINE"] = "1" 一行,让第一次运行能从 Hugging Face 下载 gpt2。
# 运行:在 ai-basics/1.8-inference 下 python sample_gpt2.py
# 输入:gpt2 权重(约 500 MB,第一次运行自动下载);2 核 CPU 上完整运行约 10 分钟。
import os, time
import torch, torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

torch.set_num_threads(2)
tok = GPT2TokenizerFast.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2").eval()
print("torch", torch.__version__, "参数量", sum(p.numel() for p in model.parameters()))

PROMPT = "The meaning of life is"
N_NEW = 40
prompt_ids = tok(PROMPT, return_tensors="pt").input_ids
print("提示词 token 数", prompt_ids.shape[1], prompt_ids[0].tolist())


def pick(logits, ids, mode, temperature=1.0, top_k=None, top_p=None, penalty=1.0):
    """从最后一个位置的 logits(形状 [词表]) 选出下一个 token 编号。"""
    logits = logits.clone()
    if penalty != 1.0:                      # 重复惩罚:出现过的 token,正分除以 penalty,负分乘以 penalty
        seen = torch.unique(ids)
        s = logits[seen]
        logits[seen] = torch.where(s < 0, s * penalty, s / penalty)
    if mode == "greedy":
        return int(torch.argmax(logits))
    logits = logits / temperature
    if top_k is not None:                   # top-k:只留分数最高的 k 个
        kth = torch.topk(logits, top_k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None:                   # top-p:按概率从高到低累加,够 p 就停
        probs = F.softmax(logits, dim=-1)
        sp, si = torch.sort(probs, descending=True)
        before = torch.cumsum(sp, 0) - sp   # 排在它前面的概率之和
        drop = before >= top_p              # 前面已经够 p 了,它就不要
        logits[si[drop]] = float("-inf")
    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, 1))


@torch.no_grad()
def generate(mode, seed=0, **kw):
    torch.manual_seed(seed)
    ids = prompt_ids[0].clone()
    for _ in range(N_NEW):
        logits = model(ids[None], use_cache=False).logits[0, -1]   # 每步把整段重新算一遍
        nxt = pick(logits, ids, mode, **kw)
        ids = torch.cat([ids, torch.tensor([nxt])])
    return ids[prompt_ids.shape[1]:].tolist()


def rep3(new_ids):
    """生成部分里的 3-gram(连续 3 个 token)中,前面已经出现过的占多少。"""
    grams = [tuple(new_ids[i:i + 3]) for i in range(len(new_ids) - 2)]
    seen, dup = set(), 0
    for g in grams:
        dup += g in seen
        seen.add(g)
    return dup, len(grams)


METHODS = [
    ("贪心", dict(mode="greedy")),
    ("温度 1.0", dict(mode="sample", temperature=1.0)),
    ("温度 0.7", dict(mode="sample", temperature=0.7)),
    ("top-k 50", dict(mode="sample", top_k=50)),
    ("top-p 0.9", dict(mode="sample", top_p=0.9)),
    ("贪心 + 重复惩罚 1.3", dict(mode="greedy", penalty=1.3)),
]

print("\n===== 种子 0,各生成 40 个 token =====")
texts = {}
for name, kw in METHODS:
    t0 = time.time()
    new = generate(seed=0, **kw)
    texts[name] = new
    d, n = rep3(new)
    print(f"\n--- {name}  (用时 {time.time()-t0:.1f} 秒, 重复 3-gram {d}/{n} = {d/n:.1%})")
    print(repr(PROMPT + tok.decode(new)))

print("\n===== 和 model.generate 核对(贪心,do_sample=False) =====")
with torch.no_grad():
    g1 = model.generate(prompt_ids, max_new_tokens=N_NEW, do_sample=False,
                        pad_token_id=tok.eos_token_id)[0, prompt_ids.shape[1]:].tolist()
    g2 = model.generate(prompt_ids, max_new_tokens=N_NEW, do_sample=False, repetition_penalty=1.3,
                        pad_token_id=tok.eos_token_id)[0, prompt_ids.shape[1]:].tolist()
print("贪心 手写 == generate:", g1 == texts["贪心"])
print("贪心+重复惩罚1.3 手写 == generate:", g2 == texts["贪心 + 重复惩罚 1.3"])

print("\n===== 10 个种子(0~9)的重复 3-gram 占比 =====")
for name, kw in METHODS:
    seeds = [0] if kw["mode"] == "greedy" else range(10)
    r = [rep3(generate(seed=s, **kw)) for s in seeds]
    vals = [d / n for d, n in r]
    print(f"{name}\t种子数 {len(vals)}\t平均 {sum(vals)/len(vals):.3f}\t最小 {min(vals):.3f}\t最大 {max(vals):.3f}\t逐个 {[round(v,3) for v in vals]}")

print("\n===== prefill 和 decode 的一步各要多久(CPU,不用 KV 缓存) =====")
with torch.no_grad():
    long_ids = tok(PROMPT * 13, return_tensors="pt").input_ids[:, :64]
    for L in (1, 64):
        x = long_ids[:, :L]
        model(x, use_cache=False)
        t0 = time.time()
        for _ in range(5):
            model(x, use_cache=False)
        print(f"一次前向,输入 {L} 个 token:{(time.time()-t0)/5*1000:.1f} 毫秒")
