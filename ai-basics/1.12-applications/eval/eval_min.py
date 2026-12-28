# 对应文章:4.4 小节(三种系统跑同一份题集,规则打分和模型裁判打分)。
# 来源:写文章时的原始脚本;最小 RAG 在这里自己实现一份(按手册条目切块),不依赖第一节的代码。
# 运行:colab run --gpu T4 --timeout 600 eval_min_colab.py(由 make_bundle.py 生成),T4 上约 3 分钟加下载;需要 GPU 和网络。
# 输入:handbook.md、eval_set.json(当前目录);输出打印到屏幕,末尾 ==JSON== 之后是结果 json。
import json, re, time, torch
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

t0 = time.time()
dev = "cuda"
doc = open("handbook.md", encoding="utf-8").read()
items = json.load(open("eval_set.json", encoding="utf-8"))

# 1. 切块:按手册条目切,一条一块
chunks = []
for m in re.finditer(r"^## (H\d\d) (.+?)\n(.+?)(?=\n## |\Z)", doc, re.S | re.M):
    chunks.append(dict(id=m.group(1), text=f"{m.group(2)}:{m.group(3).strip()}"))
print("块数", len(chunks), flush=True)

# 2. 向量化:bge-small-zh-v1.5,取 [CLS] 向量再归一化(模型说明里的用法)
EMB = "BAAI/bge-small-zh-v1.5"
et = AutoTokenizer.from_pretrained(EMB)
em = AutoModel.from_pretrained(EMB).to(dev).eval()
def embed(texts):
    x = et(texts, padding=True, truncation=True, max_length=512,
           return_tensors="pt").to(dev)
    with torch.no_grad():
        v = em(**x).last_hidden_state[:, 0]
    return torch.nn.functional.normalize(v, dim=-1)
QI = "为这个句子生成表示以用于检索相关文章:"   # bge 中文版给查询加的前缀
C = embed([c["text"] for c in chunks])

# 3. 检索:余弦相似度最高的 k 块
def retrieve(q, k):
    s = (embed([QI + q]) @ C.T)[0]
    return [chunks[i] for i in s.topk(k).indices.tolist()]

# 4. 生成:Qwen2.5-1.5B-Instruct,贪心
GEN = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(GEN)
lm = AutoModelForCausalLM.from_pretrained(GEN, dtype=torch.float16).to(dev).eval()
def chat(model, tk, msg, n=96):
    ids = tk.apply_chat_template([{"role": "user", "content": msg}],
          add_generation_prompt=True, return_tensors="pt", return_dict=True).to(dev)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=n, do_sample=False)
    return tk.decode(out[0, ids["input_ids"].shape[1]:],
                     skip_special_tokens=True).strip()

def prompt(q, ctx):
    if ctx is None:
        return f"问题:{q}\n请用一句话简短回答。"
    ref = "\n".join(f"[{c['id']}] {c['text']}" for c in ctx)
    return (f"下面是青禾科技员工手册的相关条目:\n{ref}\n\n"
            f"只根据上面的条目回答问题。问题:{q}\n请用一句话简短回答。")

# 5. 规则打分
def norm(s):
    return re.sub(r"[\s,。,.!?:;、()()]", "", s)
def exact(ans, gold):
    return int(norm(ans) == norm(gold))
def has_keys(ans, keys):
    nums = set(re.findall(r"\d+", ans.replace(",", "")))
    def one(k):
        return k in nums if k.isdigit() else k in ans
    return int(all(any(one(a) for a in k.split("|")) for k in keys))

SYS = [("none", 0), ("top1", 1), ("top3", 3)]
res = []
for it in items:
    for name, k in SYS:
        ctx = retrieve(it["q"], k) if k else None
        a = chat(lm, tok, prompt(it["q"], ctx))
        res.append(dict(id=it["id"], sys=name, ans=a,
                        got=[c["id"] for c in ctx] if ctx else [],
                        hit=int(bool(ctx) and all(s in [c["id"] for c in ctx]
                                                  for s in it["src"])),
                        em=exact(a, it["gold"]), kw=has_keys(a, it["keys"])))
        r = res[-1]   # 每题打一行,也让 colab 命令行持续收到输出
        print(it["id"], name, "命中", r["hit"], "关键数", r["kw"], flush=True)
print("生成完成", round(time.time() - t0), "秒")

# 6. 模型当裁判:给题目、标准答案、回答,只答「对」或「错」
def judge_msg(q, gold, a):
    return (f"你是阅卷老师。题目:{q}\n标准答案:{gold}\n学生回答:{a}\n"
            "学生回答的意思和标准答案一致吗?一致回答「对」,不一致回答「错」。"
            "只输出一个字。")
by_id = {it["id"]: it for it in items}
for jname in ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"]:
    if "3B" in jname:
        del lm; torch.cuda.empty_cache()
        jt = AutoTokenizer.from_pretrained(jname)
        jm = AutoModelForCausalLM.from_pretrained(jname, dtype=torch.float16).to(dev).eval()
    else:
        jt, jm = tok, lm
    key = "j15" if "1.5B" in jname else "j3"
    for r in res:
        it = by_id[r["id"]]
        out = chat(jm, jt, judge_msg(it["q"], it["gold"], r["ans"]), n=4)
        r[key] = 1 if out.startswith("对") else 0
        r[key + "_raw"] = out
        print(key, r["id"], r["sys"], r[key], flush=True)
print("裁判完成", round(time.time() - t0), "秒")

# 7. 汇总
summ = {}
for name, _ in SYS:
    rs = [r for r in res if r["sys"] == name]
    n = len(rs)
    summ[name] = dict(n=n, em=sum(r["em"] for r in rs), kw=sum(r["kw"] for r in rs),
                      j15=sum(r["j15"] for r in rs), j3=sum(r["j3"] for r in rs),
                      hit=sum(r["hit"] for r in rs))
    s = summ[name]
    print(f"{name}: 精确 {s['em']}/{n} 关键数 {s['kw']}/{n} "
          f"裁判1.5B {s['j15']}/{n} 裁判3B {s['j3']}/{n} 命中 {s['hit']}/{n}")
for key in ["j15", "j3"]:
    agree = sum(r[key] == r["kw"] for r in res)
    print(f"{key} 和关键数规则一致 {agree}/{len(res)}")
print("总耗时", round(time.time() - t0), "秒")
print("==JSON==")
print(json.dumps(dict(summary=summ, rows=res), ensure_ascii=False))
