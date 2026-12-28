# 对应文章:1.4 小节(检索分数)、1.5 小节(真实提示词)、1.7 小节(失败例子、块大小和 top-k 的取舍表)。
# 来源:写文章时的原始脚本;从 rag_min.py 导入嵌入、切块和生成函数。
# 运行:colab run --gpu T4 rag_exp.py(和 rag_min.py、docs/ 放在同一目录)。
# 输入:docs/handbook.md、docs/eval_set.json(28 道带出处的题)。
import os, re, sys, json, io, contextlib
sys.argv = sys.argv[:1]
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
with contextlib.redirect_stdout(io.StringIO()):          # 不重复打印 rag_min 的演示
    import rag_min as R
from rag_min import embed, chat, chunks, E, SYS, QP, gtok

ev = json.load(open(os.path.join(here, "docs", "eval_set.json"), encoding="utf-8"))
ids = [c[3:6] for c in chunks]


def search(q, k, CH=chunks, EM=E, src=ids):
    s = EM @ embed([QP + q])[0]
    top = s.argsort(descending=True)[:k].tolist()
    return [(src[i], round(s[i].item(), 3), CH[i]) for i in top]


print("== 1.4 检索:问题 -> top-3")
for q in ["入职满 4 年的员工,年假有几天?", "去上海出差,住宿每晚最多报多少?"]:
    print("问:", q)
    for i, s, c in search(q, 3):
        print(f"  {i} {s:.3f} {c.splitlines()[0][7:]}")

print("\n== 1.5 拼好的提示词(k=3)")
q = "入职满 4 年的员工,年假有几天?"
ctx = "\n\n".join(c for _, _, c in search(q, 3))
msgs = [{"role": "system", "content": SYS},
        {"role": "user", "content": f"资料:\n{ctx}\n\n问题:{q}"}]
p = gtok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
print("提示词 token 数:", len(gtok(p)["input_ids"]))
for line in p.splitlines():
    print("  " + line[:40] + ("…" if len(line) > 40 else ""))

print("\n== 1.7 换个说法问(k=1 和 k=3)")
trick = ["我想在家上班,需要满足什么条件?", "电脑被我摔坏了,我要掏多少钱?",
         "辞职要提前多久说?", "生孩子能休多久?", "看病的钱公司管不管?",
         "多久能拿到报销的钱?", "上班最晚几点必须到?", "出去见客户吃饭能报多少?",
         "公司给配什么样的屏幕?", "出差在当地坐出租车能报销吗?",
         "去国外出差每天给多少钱?", "去杭州出差住酒店每晚能报多少?"]
for q in trick:
    h = search(q, 3)
    print("问:", q)
    print("  top-3:", " ".join(f"{i}:{s:.3f}" for i, s, _ in h))
    for k in (1, 3):
        ctx = "\n\n".join(c for _, _, c in h[:k])
        a = chat([{"role": "system", "content": SYS},
                  {"role": "user", "content": f"资料:\n{ctx}\n\n问题:{q}"}], 80)
        print(f"  k={k}:", a.replace("\n", " ")[:56])

# 块大小:按条切 vs 按固定字数切(每块记住它来自哪一条)
items = [(c[3:6], c) for c in chunks]


def fixed(n):
    CH, src = [], []
    for i, c in items:
        body = c.split("\n", 1)[1]
        for s in range(0, len(body), n):
            CH.append(body[s:s + n]); src.append(i)
    return CH, src


print("\n== 1.7 块大小、top-k 与检索命中率(28 题)")
print("切法      块数 k 命中率 平均提示字数")
for name, (CH, src) in [("每块30字", fixed(30)), ("每块60字", fixed(60)),
                        ("按条", (chunks, ids)),
                        ("每块3条", (["\n\n".join(chunks[j:j + 3]) for j in range(0, 25, 3)],
                                     ["|".join(ids[j:j + 3]) for j in range(0, 25, 3)]))]:
    EM = embed(CH)
    for k in (1, 3, 5):
        hit, L = 0, 0
        for x in ev:
            h = search(x["q"], k, CH, EM, src)
            got = set("|".join(i for i, _, _ in h).split("|"))
            hit += all(g in got for g in x["src"])
            L += sum(len(c) for _, _, c in h)
        print(f"{name:6s} {len(CH):4d} {k} {hit:2d}/28 {L / len(ev):6.0f}")
