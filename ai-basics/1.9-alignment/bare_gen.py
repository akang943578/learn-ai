# 对应文章:第一节 1.1 小节,不加 Question/Answer 格式时的续写。
# 来源:写文章时的原始脚本 bare_gen.py;删了 HF_HUB_OFFLINE 一行。
# 运行:在 ai-basics/1.9-alignment 下 python bare_gen.py
# 输入:gpt2 权重(约 500 MB,第一次运行自动下载);CPU 上约 10 秒。
# 不加 Question/Answer 格式,只给一句问话,贪心续写 40 个 token
import os, torch, textwrap
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
p = "What is the capital of France?"
ids = tok(p, return_tensors="pt").input_ids
with torch.no_grad():
    out = model.generate(ids, max_new_tokens=40, do_sample=False,
                         pad_token_id=tok.eos_token_id)
print("提示词:", repr(p))
for line in textwrap.wrap(repr(tok.decode(out[0, ids.shape[1]:])), 60):
    print("  ", line)
