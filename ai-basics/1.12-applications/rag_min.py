# 对应文章:1.6 小节(最小 RAG),1.1、1.4、1.5 小节的真实输出也来自这里。
# 来源:写文章时的原始脚本,手册路径为相对路径 docs/handbook.md。
# 运行:colab run --gpu T4 rag_min.py [模型名],默认 Qwen2.5-1.5B-Instruct(没有 GPU 也能跑,很慢)。
# 输入:docs/handbook.md;首次运行从 Hugging Face 下载 bge-small-zh-v1.5 和 Qwen2.5-1.5B-Instruct。
import os, re, sys, textwrap, torch
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

dev = "cuda" if torch.cuda.is_available() else "cpu"
here = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(here, "docs", "handbook.md")
if not os.path.exists(path):        # 只上传了这个文件时,从仓库下载手册
    import urllib.request
    path = "handbook.md"
    urllib.request.urlretrieve("https://raw.githubusercontent.com/akang943578/"
        "learn-ai/main/ai-basics/1.12-applications/docs/handbook.md", path)
book = open(path, encoding="utf-8").read()

# 嵌入模型:把一段文字变成 512 维向量(1.3 的词向量,换成整段)
etok = AutoTokenizer.from_pretrained("BAAI/bge-small-zh-v1.5")
emod = AutoModel.from_pretrained("BAAI/bge-small-zh-v1.5").to(dev).eval()
QP = "为这个句子生成表示以用于检索相关文章:"   # bge 建议给问题加的前缀


@torch.no_grad()
def embed(texts):
    x = etok(texts, padding=True, truncation=True, max_length=512,
             return_tensors="pt").to(dev)
    v = emod(**x).last_hidden_state[:, 0]       # 取第一个位置的向量
    return torch.nn.functional.normalize(v, dim=-1)   # 长度变成 1


# 生成模型:1.9 那样对齐过、会听指令的模型
name = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-1.5B-Instruct"
gtok = AutoTokenizer.from_pretrained(name)
gmod = AutoModelForCausalLM.from_pretrained(
    name, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev)


@torch.no_grad()
def chat(msgs, n=200):
    ids = gtok.apply_chat_template(msgs, add_generation_prompt=True,
                                   return_tensors="pt", return_dict=True).to(dev)
    out = gmod.generate(**ids, max_new_tokens=n, do_sample=False)
    return gtok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)


# ---- 最小 RAG 的核心 ----
chunks = re.findall(r"^## .+\n.+", book, re.M)      # 1. 按条切块:25 块
E = embed(chunks)                                    # 2. 每块变成向量
SYS = "只根据资料回答,资料里没有就说不知道。"


def rag(q, k=3):
    s = E @ embed([QP + q])[0]                       # 3. 余弦相似度
    top = s.argsort(descending=True)[:k]             #    取最像的 k 块
    ctx = "\n\n".join(chunks[i] for i in top)
    msgs = [{"role": "system", "content": SYS},      # 4. 拼进提示词
            {"role": "user", "content": f"资料:\n{ctx}\n\n问题:{q}"}]
    hits = [(chunks[i][3:6], round(s[i].item(), 3)) for i in top]
    return chat(msgs), hits                          # 5. 生成
# ---- 核心到此 ----


def show(t, w=32):
    for line in t.strip().splitlines():
        for part in textwrap.wrap(line, w) or [""]:
            print("  " + part)


qs = ["青禾科技入职满 4 年的员工,年假有几天?",
      "去上海出差,住宿每晚最多能报销多少钱?"]
print("切块数:", len(chunks), " 向量形状:", tuple(E.shape))
for q in qs:
    print("\n问:", q)
    print("[不查资料]")
    show(chat([{"role": "user", "content": q}]))
    ans, hits = rag(q)
    print("[RAG top-3]", " ".join(f"{i}:{s}" for i, s in hits))
    show(ans)
