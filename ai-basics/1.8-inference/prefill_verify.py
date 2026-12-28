# 对应文章:第一节 1.2(prefill 一次算多个 token)和第五节 5.2(贪心验证)。
# 来源:写文章时的补充脚本;删了 HF_HUB_OFFLINE 一行。
# 运行:在 ai-basics/1.8-inference 下 python prefill_verify.py
# 输入:gpt2 和 distilgpt2 权重(第一次运行自动下载);2 核 CPU 上约 20 秒。
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

torch.set_num_threads(2)
tok = AutoTokenizer.from_pretrained("gpt2")
big = AutoModelForCausalLM.from_pretrained("gpt2").eval()
draft = AutoModelForCausalLM.from_pretrained("distilbert/distilgpt2").eval()
show = lambda t: repr(tok.decode([t]))

# ---- 1. prefill:一次前向 vs 逐个喂(带 KV 缓存) ----
ids = tok("The meaning of life is").input_ids
with torch.no_grad():
    once = big(input_ids=torch.tensor([ids])).logits[0]   # (5, 50257)
    cache = DynamicCache(); step = []
    for t in ids:                                        # 每次只喂 1 个
        out = big(input_ids=torch.tensor([[t]]),
                  past_key_values=cache, use_cache=True)
        step.append(out.logits[0, -1])
step = torch.stack(step)
print("提示词 token:", ids)
print("位置 输入        一次前向预测   逐个喂预测    一样")
for i, t in enumerate(ids):
    a, b = int(once[i].argmax()), int(step[i].argmax())
    print(f"{i:>3}  {show(t):<10}  {show(a):<12}  {show(b):<12}  {a == b}")
print(f"logits 最大差 {(once - step).abs().max().item():.2e}")

# ---- 2. 投机解码一轮:草稿贪心猜 4 个,大模型一次前向验证 ----
k = 4
ids = tok("In machine learning, a neural network is").input_ids
L = len(ids)
with torch.no_grad():
    g = list(ids)
    for _ in range(k):                                    # 草稿逐个猜
        g.append(int(draft(input_ids=torch.tensor([g])).logits[0, -1].argmax()))
    guess = g[L:]
    lg = big(input_ids=torch.tensor([ids + guess])).logits[0]
pred = lg[L - 1:].argmax(-1).tolist()   # pred[j]:看到前 j 个草稿后大模型选的
print(f"\n提示词 {L} 个 token,草稿猜:", [tok.decode([t]) for t in guess])
print("喂进去的最后一个  大模型预测    草稿猜的      结果")
n = 0
while n < k and guess[n] == pred[n]: n += 1
for j in range(k + 1):
    fed = show((ids + guess)[L - 1 + j])
    dg = show(guess[j]) if j < k else "(没有)"
    res = "接受" if j < n else ("换成大模型的" if j == n else "丢掉")
    if j == k and n == k: res = "白送"
    print(f"  {fed:<14}  {show(pred[j]):<12}  {dg:<12}  {res}")
print(f"接受 {n} 个,这轮共产出 {n + 1} 个 token")
with torch.no_grad():                                     # 对照:大模型自己贪心
    s = list(ids)
    for _ in range(n + 1):
        s.append(int(big(input_ids=torch.tensor([s])).logits[0, -1].argmax()))
print("和大模型自己逐个贪心相同:", s[L:] == guess[:n] + [pred[n]])
