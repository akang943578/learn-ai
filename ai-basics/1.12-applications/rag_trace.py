# 对应文章:1.8 小节(谁决定去查:用一个问题把最小 RAG 从头走一遍)。
# 来源:写文章时的原始脚本;步骤和 rag_min.py 的 rag 函数一样,只是每一步都打印中间结果。
# 运行:colab run --gpu T4 rag_trace.py,T4 上约 2 分钟(含下载模型);没有 GPU 也能跑,生成那步很慢。
# 输入:docs/handbook.md(不在时从本仓库下载);首次运行下载 bge-small-zh-v1.5 和 Qwen2.5-1.5B-Instruct。
import os, re, textwrap, urllib.request, torch
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

dev = "cuda" if torch.cuda.is_available() else "cpu"
here = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(here, "docs", "handbook.md")
if not os.path.exists(path):
    path = "handbook.md"
    urllib.request.urlretrieve("https://raw.githubusercontent.com/akang943578/"
        "learn-ai/main/ai-basics/1.12-applications/docs/handbook.md", path)
book = open(path, encoding="utf-8").read()

etok = AutoTokenizer.from_pretrained("BAAI/bge-small-zh-v1.5")
emod = AutoModel.from_pretrained("BAAI/bge-small-zh-v1.5").to(dev).eval()
QP = "为这个句子生成表示以用于检索相关文章:"


@torch.no_grad()
def embed(texts):
    x = etok(texts, padding=True, truncation=True, max_length=512,
             return_tensors="pt").to(dev)
    v = emod(**x).last_hidden_state[:, 0]
    return torch.nn.functional.normalize(v, dim=-1)


print("== 第 0 步(事先做一次):切块、算向量")
chunks = re.findall(r"^## .+\n.+", book, re.M)
E = embed(chunks)
print("块数:", len(chunks), " 向量表形状:", tuple(E.shape))
print("H03 的向量前 4 个数:", [round(x, 4) for x in E[2, :4].tolist()])

q = "入职满 4 年的员工,年假有几天?"
print("\n== 第 1 步:问题加前缀,算成向量")
print("送进嵌入模型的文字:", QP + q)
v = embed([QP + q])[0]
print("问题向量形状:", tuple(v.shape))
print("前 4 个数:", [round(x, 4) for x in v[:4].tolist()])
print("长度:", round(v.norm().item(), 4))

print("\n== 第 2 步:和 25 个向量算余弦相似度")
s = E @ v
print("分数个数:", s.numel())
order = s.argsort(descending=True).tolist()
for r, i in enumerate(order[:5], 1):
    print(f"  第 {r} 名 {chunks[i][3:6]} {s[i].item():.3f}"
          f" {chunks[i].splitlines()[0][7:]}")
print(f"  最后一名 {chunks[order[-1]][3:6]} {s[order[-1]].item():.3f}")

print("\n== 第 3 步:取前 3 条原文")
top = order[:3]
ctx = "\n\n".join(chunks[i] for i in top)
print("拼起来的资料:", len(ctx), "个字符")

print("\n== 第 4 步:拼成提示词")
SYS = "只根据资料回答,资料里没有就说不知道。"
msgs = [{"role": "system", "content": SYS},
        {"role": "user", "content": f"资料:\n{ctx}\n\n问题:{q}"}]
gname = "Qwen/Qwen2.5-1.5B-Instruct"
gtok = AutoTokenizer.from_pretrained(gname)
p = gtok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
print("提示词 token 数:", len(gtok(p)["input_ids"]))

print("\n== 第 5 步:交给生成模型(模型第一次出场)")
gmod = AutoModelForCausalLM.from_pretrained(
    gname, dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev)
ids = gtok(p, return_tensors="pt").to(dev)
with torch.no_grad():
    out = gmod.generate(**ids, max_new_tokens=80, do_sample=False)
ans = gtok.decode(out[0, ids.input_ids.shape[1]:], skip_special_tokens=True)
for line in textwrap.wrap(ans.replace("\n", " "), 32):
    print("  " + line)
