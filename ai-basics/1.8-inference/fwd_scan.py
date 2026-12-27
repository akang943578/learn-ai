# 对应文章:第五节 5.4 小节,gpt2 一次前向新喂 m 个 token 的耗时。
# 来源:写文章时的补充脚本;删了 HF_HUB_OFFLINE 一行。
# 运行:在 ai-basics/1.8-inference 下 python fwd_scan.py
# 输入:gpt2 权重;约 1 分钟。
# 补充:gpt2 一次前向新喂 m 个 token 的耗时(上文 50 个 token 已在 KV 缓存里)
import os, time, statistics
import torch
from transformers import AutoModelForCausalLM, DynamicCache
torch.set_num_threads(2)
big = AutoModelForCausalLM.from_pretrained("gpt2").eval()
base = torch.randint(0, 50000, (1, 50), generator=torch.Generator().manual_seed(0))
with torch.no_grad():
    for m in (1, 2, 3, 4, 8, 16, 32, 64):
        new = torch.randint(0, 50000, (1, m), generator=torch.Generator().manual_seed(1)); ts = []
        for r in range(23):
            c = DynamicCache(); big(input_ids=base, past_key_values=c, use_cache=True)
            t = time.perf_counter(); big(input_ids=new, past_key_values=c, use_cache=True)
            if r >= 3: ts.append(time.perf_counter() - t)
        md = statistics.median(ts)
        print(f"新喂 {m:2d} 个 token: {md*1000:6.1f} ms, 平均每个 {md*1000/m:5.1f} ms")
