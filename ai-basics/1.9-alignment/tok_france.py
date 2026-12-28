# 对应文章:第二节 2.1、2.3 小节,France 那条样本切成 token 后的标签。
# 来源:写文章时的原始脚本 tok_france.py;数据路径改成 data/sft_data.json。
# 运行:在 ai-basics/1.9-alignment 下 python tok_france.py
# 输入:gpt2 分词器、data/sft_data.json;几秒。
import json
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("gpt2")
d = json.load(open("data/sft_data.json"))
ex = d["train"][0]
P = "### Instruction:\n{}\n### Response:\n"
p = tok(P.format(ex["instruction"])).input_ids
r = tok(ex["response"] + tok.eos_token).input_ids
print("prompt", len(p), "response", len(r))
for i, t in enumerate(p + r):
    lab = -100 if i < len(p) else t
    print(f"{i:2d} {tok.decode([t])!r:16} label={lab}")
