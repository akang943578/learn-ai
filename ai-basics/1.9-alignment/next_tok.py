# 对应文章:第一节 1.2 小节「它为什么这样写」的下一个 token 概率表。
# 来源:写文章时的原始脚本 next_tok.py;删了 HF_HUB_OFFLINE 一行。
# 运行:在 ai-basics/1.9-alignment 下 python next_tok.py
# 输入:gpt2 权重(约 500 MB,第一次运行自动下载);CPU 上约 10 秒。
# GPT-2 看完提示词后,下一个 token 的前 5 名和概率
import os, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
prompts = ["What is the capital of France?",
           "Question: What is the capital of France?\nAnswer:"]
for p in prompts:
    ids = tok(p, return_tensors="pt").input_ids
    with torch.no_grad():
        probs = model(ids).logits[0, -1].softmax(-1)
    print("提示词:", repr(p))
    top = probs.topk(5)
    for pr, i in zip(top.values, top.indices):
        print(f"   {tok.decode(int(i))!r:12} {pr.item():.1%}")
    pid = tok(" Paris").input_ids[0]
    print(f"   ' Paris' 排第 {int((probs > probs[pid]).sum()) + 1},"
          f" {probs[pid].item():.2%}")
