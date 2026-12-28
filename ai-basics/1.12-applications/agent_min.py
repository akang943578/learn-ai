# 对应文章:3.3 小节(Agent 循环的代码)、3.4 小节(真实运行)、3.5 小节(问题和防护)、3.7 小节(轮数和 token 数)。
# 来源:写文章时的原始脚本;工具和第二节同样做法(计算器用 ast 白名单,查手册数两字片段重合)。
# 运行:python agent_min.py [模型名] [--v2|--v3|--v4],模型默认 Qwen/Qwen2.5-1.5B-Instruct;各版见 3.4。
# 输入:docs/handbook.md(青禾科技手册,本目录下的 docs 文件夹);--v3、--v4 下载 bge-small-zh-v1.5,--v4 要 bitsandbytes。T4 上每个模型约 2 分钟。
import ast, json, operator, os, re, sys, time

# ---------- 工具一:计算器。只认数字和 + - * / ( ),不用 eval ----------
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.USub: operator.neg}

def _ev(n):
    if isinstance(n, ast.Constant) and type(n.value) in (int, float):
        return n.value
    if isinstance(n, ast.BinOp) and type(n.op) in OPS:
        return OPS[type(n.op)](_ev(n.left), _ev(n.right))
    if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
        return OPS[type(n.op)](_ev(n.operand))
    raise ValueError("只支持数字和 + - * / ( )")

def calculator(expression):
    v = _ev(ast.parse(expression.replace("×", "*"), mode="eval").body)
    return str(int(v) if v == int(v) else round(v, 6))

# ---------- 工具二:查手册。按「## 」切条目,返回两字片段重合最多的 1 条 ----------
V4 = "--v4" in sys.argv                                # 第四版:7B 4bit + 格式检查
V3 = "--v3" in sys.argv or V4                          # 第三版:换向量检索
V2 = "--v2" in sys.argv or V3                          # 第三版包含第二版的改动

def load_handbook():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "handbook.md")
    if not os.path.exists(p):
        p = os.path.join("docs", "handbook.md")        # colab run 时在当前目录
    text = open(p, encoding="utf-8").read()
    return [b.strip() for b in re.split(r"\n(?=## )", text) if b.startswith("## ")]

def grams(s):
    s = re.sub(r"\s+", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)}

def search_handbook(query):
    if V3:
        return vector_search(query)
    return max(ENTRIES, key=lambda e: len(grams(query) & grams(e)))

# 第三版的查手册:第一节的向量检索(bge-small-zh-v1.5,按条切,返回最像的 2 条)
EMB = {}
RANKS = []
QP = "为这个句子生成表示以用于检索相关文章:"   # bge 建议给问题加的前缀

def embed(texts):
    import torch
    if not EMB:
        from transformers import AutoModel, AutoTokenizer
        EMB["tok"] = AutoTokenizer.from_pretrained("BAAI/bge-small-zh-v1.5")
        EMB["mod"] = AutoModel.from_pretrained("BAAI/bge-small-zh-v1.5").cuda().eval()
    with torch.no_grad():
        x = EMB["tok"](texts, padding=True, truncation=True, max_length=512,
                       return_tensors="pt").to("cuda")
        v = EMB["mod"](**x).last_hidden_state[:, 0]  # 取第一个位置的向量
        return torch.nn.functional.normalize(v, dim=-1)

def vector_search(query, k=2):
    if "E" not in EMB:
        EMB["E"] = embed(ENTRIES)                    # 每条手册变成向量
    s = EMB["E"] @ embed([QP + query])[0]            # 余弦相似度
    order = s.argsort(descending=True).tolist()
    top = order[:k]
    h11 = next(i for i, e in enumerate(ENTRIES) if e.startswith("## H11"))
    RANKS.append((query, order.index(h11) + 1))       # 记下 H11 排第几
    return "\n\n".join(ENTRIES[i] for i in top)

TOOLS = [
    {"type": "function", "function": {
        "name": "calculator", "description": "计算算术表达式,支持 + - * / 和括号",
        "parameters": {"type": "object", "required": ["expression"],
                       "properties": {"expression": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "search_handbook",
        "description": "在青禾科技员工手册里查一条规定,返回最相关的条目原文",
        "parameters": {"type": "object", "required": ["query"],
                       "properties": {"query": {"type": "string"}}}}},
]
FUNCS = {"calculator": calculator, "search_handbook": search_handbook}

def run_tool(text):
    try:
        call = json.loads(text)
        return FUNCS[call["name"]](**call["arguments"])
    except Exception as e:
        return f"错误: {type(e).__name__}: {e}"

SYSTEM_V1 = ("你是青禾科技的报销助手。手册内容你不知道,必须用 search_handbook 查;"
          "所有算术必须用 calculator 算。每次只调用一个工具。"
          "信息够了就直接给出最终答案,不再调用工具。")
# 第二版(3.5 节的改进):每条规定分开查,看到结果之前不许写数字
SYSTEM = SYSTEM_V1 + ("题目涉及几条规定,就分几次查,一次查一条。"
          "没查到的数字不许自己假设。等看到上一个工具的结果,再决定下一步。")

# 第四版的格式检查:回复里没有便条,却像代码或半截便条,就不算完成
NUDGE = "请用约定格式调用工具,或直接给出最终答案"
def looks_wrong(reply):
    return bool(re.search(r"```|<tool_call|\{\s*\"name\"|^\s*\w+\s*=\s*\S", reply, re.M))

# ---------- Agent 循环(文章 3.3 节贴的就是这一段) ----------
def agent(question, chat, max_rounds=6):
    msgs = [{"role": "system", "content": SYSTEM if V2 else SYSTEM_V1},
            {"role": "user", "content": question}]
    seen, log = set(), []
    for r in range(1, max_rounds + 1):
        reply, ntok = chat(msgs)                       # 想:模型写下一步
        msgs.append({"role": "assistant", "content": reply})
        calls = re.findall(r"<tool_call>(.*?)</tool_call>", reply, re.S)
        if not calls and V4 and looks_wrong(reply):    # 第四版:格式不对,再给一次机会
            log.append((r, reply, NUDGE, ntok))
            msgs.append({"role": "user", "content": NUDGE})
            continue
        if not calls:                                  # 不再调用工具 = 完成
            log.append((r, reply, None, ntok))
            return reply, log
        call = calls[0]                                # 一轮只执行一个
        if V2:                                         # 删掉第一个之后编的内容
            reply = reply.split("</tool_call>")[0] + "</tool_call>"
            msgs[-1]["content"] = reply
        key = re.sub(r"\s+", "", call)
        if key in seen:                                # 防护:重复调用
            result = "错误: 这个调用刚才做过了,结果在上面,请直接用"
        else:
            seen.add(key)
            result = run_tool(call)                    # 做:程序执行
        log.append((r, reply, result, ntok))
        msgs.append({"role": "tool", "content": result})  # 看:结果拼回去
    return "到达轮数上限,没有完成", log

# ---------- 模型 ----------
def make_chat(name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if V4:                                             # 7B 用 4bit 加载,省显存
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(
            name, quantization_config=q, device_map="cuda")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            name, torch_dtype=torch.float16, device_map="cuda")
    print(f"模型显存 {torch.cuda.memory_allocated() / 2**30:.2f} GB")
    def chat(msgs):
        ids = tok.apply_chat_template(msgs, tools=TOOLS, add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True).to("cuda")
        out = model.generate(**ids, max_new_tokens=300, do_sample=False)
        new = out[0, ids["input_ids"].shape[1]:]
        text = tok.decode(new).replace("<|im_end|>", "").replace("<|endoftext|>", "")
        return text.strip(), len(new)
    return chat

def show(s, w=32):
    for line in s.splitlines() or [""]:
        for i in range(0, max(len(line), 1), w):
            print("    " + line[i:i + w])

TASKS = [
    "我去上海出差 3 天,住 2 晚,按手册补贴和住宿一共最多能报多少钱?",
    "我入职 4 年了,今年的年假天数加上带薪病假天数,一共几天?",
    "我去杭州出差 5 天,住 4 晚,按手册补贴和住宿一共最多能报多少钱?",
]

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a not in ("--v2", "--v3", "--v4")]
    name = args[0] if args else "Qwen/Qwen2.5-1.5B-Instruct"
    ENTRIES = None
    chat = make_chat(name)
    print("模型:", name, "第四版" if V4 else "第三版" if V3 else
          "第二版" if V2 else "第一版")
    summary = []
    for i, q in enumerate(TASKS, 1):
        ENTRIES = load_handbook()
        t0 = time.time()
        ans, log = agent(q, chat)
        dt = time.time() - t0
        print(f"\n=== 任务 {i} ===")
        show(q)
        for r, reply, result, ntok in log:
            print(f"-- 第 {r} 轮 模型写了({ntok} token):")
            show(reply)
            if result == NUDGE:
                print("   程序回复(格式检查):")
                show(result)
            elif result is not None:
                print("   程序执行结果:")
                if V3 and result.startswith("## "):   # 两条结果,先列条目号
                    print("    查到:", " ".join(re.findall(r"## (H\d+)", result)))
                show(result.replace("\n", " ")[:96])
        tok = sum(x[3] for x in log)
        print(f"轮数 {len(log)} 生成 token {tok} 耗时 {dt:.1f} 秒")
        summary.append({"task": i, "rounds": len(log), "tokens": tok,
                        "seconds": round(dt, 1), "answer": ans})
    if V3:                                             # H11 排第几(共 25 条)
        print("\nH11 排名(本次的查询)")
        for qq, rk in RANKS:
            print(f"  第 {rk:2d} 名  {qq[:24]}")
        RANKS.clear()
        for qq in ["出差补贴和住宿规定", "入职4年后年假和带薪病假天数规定"]:
            vector_search(qq)                          # 第三版用过的查询
        print("H11 排名(第三版的查询)")
        for qq, rk in RANKS:
            print(f"  第 {rk:2d} 名  {qq[:24]}")
    import torch
    print(f"显存峰值 {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    print("\nSUMMARY")
    for s in summary:
        print(json.dumps({k: v for k, v in s.items() if k != "answer"}))
