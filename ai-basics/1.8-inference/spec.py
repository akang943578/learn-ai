# 对应文章:第五节 5.4 小节,GPT-2 当大模型、DistilGPT2 当草稿的贪心投机解码。
# 来源:写文章时的原始脚本;删了 HF_HUB_OFFLINE 一行;结果写进当前目录 spec.json(写文章时的那份在 results/)。
# 运行:在 ai-basics/1.8-inference 下 python spec.py
# 输入:gpt2 和 distilgpt2 权重(合计约 850 MB,第一次运行自动下载);2 核 CPU 上约 9 分钟。
# 贪心投机解码:大模型 gpt2(1.24 亿参数),草稿模型 distilgpt2(8200 万参数,词表相同)
# 两个模型都用 KV 缓存(past_key_values);普通生成同样用 KV 缓存,对比公平。
import os, time, json, statistics
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

torch.set_num_threads(2)
tok = AutoTokenizer.from_pretrained("gpt2")
big = AutoModelForCausalLM.from_pretrained("gpt2").eval()
draft = AutoModelForCausalLM.from_pretrained("distilbert/distilgpt2").eval()
nparam = lambda m: sum(p.numel() for p in m.parameters())
print("大模型 gpt2 参数", nparam(big), "层数", big.config.n_layer)
print("草稿 distilgpt2 参数", nparam(draft), "层数", draft.config.n_layer)
print("词表相同:", tok.get_vocab() == AutoTokenizer.from_pretrained("distilbert/distilgpt2").get_vocab())

PROMPTS = ["The history of the city of London begins",
           "In machine learning, a neural network is",
           "Once upon a time, there was a little girl who"]
NEW = 100


@torch.no_grad()
def greedy(model, ids):
    """普通贪心生成:每次大模型前向只产出 1 个 token。返回 (新 token, 前向次数)"""
    ids = list(ids); n0 = len(ids); cache = DynamicCache(); calls = 0
    while len(ids) - n0 < NEW:
        x = torch.tensor([ids[cache.get_seq_length():]])
        out = model(input_ids=x, past_key_values=cache, use_cache=True); calls += 1
        ids.append(int(out.logits[0, -1].argmax()))
    return ids[n0:], calls


@torch.no_grad()
def spec(ids, k):
    """贪心投机解码。返回 (新 token, 大模型前向次数, 草稿提出数, 草稿被接受数, 草稿耗时, 大模型耗时)"""
    ids = list(ids); n0 = len(ids)
    bc, dc = DynamicCache(), DynamicCache()
    calls = proposed = accepted = 0; td = tb = 0.0
    while len(ids) - n0 < NEW:
        # 1. 草稿模型一个接一个猜 k 个
        t = time.perf_counter(); guess = []
        for _ in range(k):
            x = torch.tensor([(ids + guess)[dc.get_seq_length():]])
            guess.append(int(draft(input_ids=x, past_key_values=dc, use_cache=True).logits[0, -1].argmax()))
        td += time.perf_counter() - t
        # 2. 大模型一次前向检查全部 k 个
        t = time.perf_counter(); L = len(ids)
        x = torch.tensor([(ids + guess)[bc.get_seq_length():]])
        lg = big(input_ids=x, past_key_values=bc, use_cache=True).logits[0]
        g = lg[-(k + 1):].argmax(-1).tolist()   # g[j]:大模型在「已有 + 前 j 个草稿」之后选的 token
        calls += 1; tb += time.perf_counter() - t
        # 3. 接受和大模型 argmax 相同的前缀;第一个不同处换成大模型的;全对就白送第 k+1 个
        n = 0
        while n < k and guess[n] == g[n]: n += 1
        ids += guess[:n] + [g[n]]
        proposed += k; accepted += n
        # 4. 缓存里只留已确认的 token(最后一个新 token 下一轮再喂)
        bc.crop(L + n); dc.crop(min(dc.get_seq_length(), L + n))
    return ids[n0:n0 + NEW], calls, proposed, accepted, td, tb


def timed(f, *a):
    t = time.perf_counter(); r = f(*a); return r, time.perf_counter() - t


res = {"base": {}, "spec": {}, "hf": {}}
for pi, p in enumerate(PROMPTS):
    ids = tok(p).input_ids
    ts = []
    for _ in range(3):
        (ref, calls), dt = timed(greedy, big, ids); ts.append(dt)
    res["base"][pi] = dict(t=statistics.median(ts), ts=ts, calls=calls)
    print(f"\n提示词{pi} {p!r} ({len(ids)} 个 token)")
    print(f"  普通贪心: 前向 {calls} 次, 耗时 {[round(x,2) for x in ts]} 中位数 {statistics.median(ts):.2f}s")
    print("  生成:", repr(tok.decode(ref)[:120]))
    for k in (2, 4, 6):
        ts = []
        for _ in range(3):
            (out, calls, pr, ac, td, tb), dt = timed(spec, ids, k); ts.append(dt)
        same = out == ref
        res["spec"][f"{pi}_{k}"] = dict(t=statistics.median(ts), ts=ts, calls=calls, proposed=pr, accepted=ac,
                                        acc_rate=ac / pr, tok_per_call=NEW / calls, td=td, tb=tb, same=same)
        print(f"  k={k}: 和普通贪心逐 token 相同 {same}; 大模型前向 {calls} 次, 每次平均产出 {NEW/calls:.2f} 个;"
              f" 接受 {ac}/{pr} = {ac/pr:.3f}; 耗时 {[round(x,2) for x in ts]} 中位数 {statistics.median(ts):.2f}s"
              f" (最后一次: 草稿 {td:.2f}s 大模型 {tb:.2f}s)")
        if not same:
            d = next(i for i in range(NEW) if out[i] != ref[i]); print("    第一个不同的位置", d)
    # HF 自带的 assistant_model
    x = torch.tensor([ids]); ts = []
    for _ in range(3):
        t = time.perf_counter()
        o = big.generate(x, max_new_tokens=NEW, min_new_tokens=NEW, do_sample=False, assistant_model=draft,
                         pad_token_id=tok.eos_token_id)
        ts.append(time.perf_counter() - t)
    hf = o[0, len(ids):].tolist()
    ts2 = []
    for _ in range(3):
        t = time.perf_counter()
        o2 = big.generate(x, max_new_tokens=NEW, min_new_tokens=NEW, do_sample=False, pad_token_id=tok.eos_token_id)
        ts2.append(time.perf_counter() - t)
    res["hf"][pi] = dict(t=statistics.median(ts), t_plain=statistics.median(ts2), same=hf == ref,
                         same_plain=o2[0, len(ids):].tolist() == ref)
    print(f"  HF generate(assistant_model=distilgpt2): 和手写普通贪心相同 {hf == ref}, 中位数 {statistics.median(ts):.2f}s;"
          f" HF generate 不带草稿: 相同 {o2[0, len(ids):].tolist() == ref}, 中位数 {statistics.median(ts2):.2f}s")

print("\nHF 草稿默认设置: num_assistant_tokens", draft.generation_config.num_assistant_tokens,
      "schedule", draft.generation_config.num_assistant_tokens_schedule)

# 大模型一次前向喂 m 个新 token 要多久(上文已有 50 个 token 在缓存里)
@torch.no_grad()
def fwd_time(model, m, ctx=50, rep=30):
    base = torch.randint(0, 50000, (1, ctx), generator=torch.Generator().manual_seed(0))
    new = torch.randint(0, 50000, (1, m), generator=torch.Generator().manual_seed(1))
    ts = []
    for r in range(rep + 3):
        c = DynamicCache(); model(input_ids=base, past_key_values=c, use_cache=True)
        t = time.perf_counter(); model(input_ids=new, past_key_values=c, use_cache=True)
        if r >= 3: ts.append(time.perf_counter() - t)
    return statistics.median(ts)

res["fwd"] = {}
print("\n一次前向的耗时(上文 50 个 token 已在缓存,中位数 30 次):")
for m in (1, 3, 5, 7):
    tb_, td_ = fwd_time(big, m), fwd_time(draft, m)
    res["fwd"][m] = dict(big=tb_, draft=td_)
    print(f"  新喂 {m} 个 token: gpt2 {tb_*1000:.1f} ms, distilgpt2 {td_*1000:.1f} ms")
json.dump(res, open("spec.json", "w"), ensure_ascii=False, indent=1)
