# 对应文章:第一节 1.2 小节「GPT-2 加不加思维链」。
# 来源:写文章时的原始脚本,删了 HF_HUB_OFFLINE。
# 运行:在 ai-basics/1.10-reasoning-rl 下 python demo_gpt2.py
# 输入:gpt2 权重(第一次运行自动下载),CPU 约 1 分钟。
import os, re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.manual_seed(0)
tok=AutoTokenizer.from_pretrained("gpt2"); m=AutoModelForCausalLM.from_pretrained("gpt2").eval()
DIRECT="Q: What is {a} + {b}?\nA:"
COT=("Q: What is 27 + 15?\nA: Add the ones: 7 + 5 = 12, write 2 carry 1. "
     "Add the tens: 2 + 1 + 1 = 4. So the answer is 42.\n\n"
     "Q: What is {a} + {b}?\nA:")
def gen(p,n=60):
    ids=tok(p,return_tensors="pt").input_ids
    with torch.no_grad():
        o=m.generate(ids,max_new_tokens=n,do_sample=False,pad_token_id=tok.eos_token_id)
    return tok.decode(o[0,ids.shape[1]:])
def ok(txt,ans,cot):
    if cot:
        mm=re.search(r"answer is (\d+)",txt)
        return bool(mm) and int(mm.group(1))==ans
    mm=re.search(r"\d+",txt)
    return bool(mm) and int(mm.group(0))==ans
a,b=47,38
for name,t,c in (("direct",DIRECT,False),("few-shot CoT",COT,True)):
    out=gen(t.format(a=a,b=b))
    print(f"[{name}] 题目 {a}+{b}={a+b}"); print(repr(out[:200])); print("correct:",ok(out,a+b,c)); print()
import random
random.seed(1); qs=[(random.randint(10,99),random.randint(10,99)) for _ in range(20)]
res={}
for name,t,c in (("direct",DIRECT,False),("few-shot CoT",COT,True)):
    res[name]=sum(ok(gen(t.format(a=x,b=y)),x+y,c) for x,y in qs)
print("20 道两位数加法答对数:",res)
