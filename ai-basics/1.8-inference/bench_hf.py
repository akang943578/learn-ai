# 对应文章:第三节 3.5 小节,Hugging Face gpt2 的 use_cache 开和关。
# 来源:写文章时的原始脚本;只删了 HF_HUB_OFFLINE 一行。
# 运行:在 ai-basics/1.8-inference 下 python bench_hf.py
# 输入:gpt2 权重;约 2 分钟。
# Hugging Face 的 gpt2(1.24 亿参数)在 CPU 上:generate 开/关 KV 缓存,各生成 100 个词元,3 次取中位数
import os, time, statistics, torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.set_num_threads(2)
tok = AutoTokenizer.from_pretrained("gpt2")
m = AutoModelForCausalLM.from_pretrained("gpt2").eval()
print("torch", torch.__version__, "transformers", transformers.__version__,
      "参数", sum(p.numel() for p in m.parameters()))
x = tok("ROMEO:", return_tensors="pt")
kw = dict(max_new_tokens=100, min_new_tokens=100, do_sample=False, pad_token_id=tok.eos_token_id)
m.generate(**x, max_new_tokens=5, do_sample=False, pad_token_id=tok.eos_token_id)   # 预热
outs = {}
for uc in (True, False):
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        with torch.no_grad():
            o = m.generate(**x, use_cache=uc, **kw)
        ts.append(time.perf_counter() - t0)
    outs[uc] = o
    t = statistics.median(ts)
    print(f"use_cache={uc!s:5}: 新词元 {o.shape[1]-x['input_ids'].shape[1]} 个,中位数 {t:6.2f} 秒,"
          f"每个 {1000*t/100:6.1f} 毫秒;3 次 {[round(v, 2) for v in ts]}", flush=True)
print("两种输出相同:", torch.equal(outs[True], outs[False]))
print("开头:", repr(tok.decode(outs[True][0])[:80]))
