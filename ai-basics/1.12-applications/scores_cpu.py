# 对应文章:1.7 小节,图 rag_scores(25 块各自的相似度)的数据。
# 来源:写文章时的原始脚本;只用嵌入模型,不用生成模型,在云服务器 CPU 上跑。
# 运行:python scores_cpu.py > scores_cpu.out(在本目录下,几十秒)。
# 输入:docs/handbook.md、docs/eval_set.json;首次运行下载 bge-small-zh-v1.5。
import json, re, torch
from transformers import AutoTokenizer, AutoModel
tok = AutoTokenizer.from_pretrained("BAAI/bge-small-zh-v1.5")
mod = AutoModel.from_pretrained("BAAI/bge-small-zh-v1.5").eval()
QP = "为这个句子生成表示以用于检索相关文章:"
book = open("docs/handbook.md", encoding="utf-8").read()
chunks = re.findall(r"^## .+\n.+", book, re.M)
ids = [c[3:6] for c in chunks]


@torch.no_grad()
def embed(x):
    x = tok(x, padding=True, truncation=True, max_length=512, return_tensors="pt")
    return torch.nn.functional.normalize(mod(**x).last_hidden_state[:, 0], dim=-1)


E = embed(chunks)
res = {}
for q in ["入职满 4 年的员工,年假有几天?", "我想在家上班,需要满足什么条件?",
          "我想远程办公,需要满足什么条件?"]:
    s = (E @ embed([QP + q])[0]).tolist()
    res[q] = s
    top = sorted(range(25), key=lambda i: -s[i])[:3]
    print(q)
    print("  top-3:", " ".join(f"{ids[i]}:{s[i]:.3f}" for i in top),
          " H02:", f"{s[1]:.3f}")
ev = json.load(open("docs/eval_set.json", encoding="utf-8"))
print("多条出处的题:", [x["id"] for x in ev if len(x["src"]) > 1])
json.dump(res, open("scores_cpu.json", "w"), ensure_ascii=False)
