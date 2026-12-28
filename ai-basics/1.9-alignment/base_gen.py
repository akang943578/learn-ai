# 对应文章:第一节 1.1 小节「拿 GPT-2 直接问问题」。
# 来源:写文章时的原始脚本 base_gen.py;删了 HF_HUB_OFFLINE 一行。
# 运行:在 ai-basics/1.9-alignment 下 python base_gen.py
# 输入:gpt2 权重(约 500 MB,第一次运行自动下载);CPU 上约 10 秒。
# 预训练模型 gpt2 直接拿来问问题:贪心生成 40 个 token
import os, torch, textwrap
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
prompts = ["Question: What is the capital of France?\nAnswer:",
           "Give me three tips for staying healthy."]
for p in prompts:
    ids = tok(p, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=40, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    new = tok.decode(out[0, ids.shape[1]:])
    print("提示词:", repr(p))
    for line in textwrap.wrap(repr(new), 60):
        print("  ", line)
