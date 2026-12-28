# 对应文章:2.6 小节(模型怎么决定调不调:下一个 token 是 <tool_call> 的概率)、2.8 小节(格式检查的报错、约束解码演示)。
# 来源:写文章时的原始脚本;只做前向看下一个 token 的概率,不做长生成。工具说明和 tools_lib.py 相同,这里内嵌一份,方便单文件上传。
# 运行:colab run --gpu T4 --timeout 0 tool_decide.py,T4 上约 3 分钟(含下载 1.5B、3B 两个模型);也可在有 GPU 的机器上 python tool_decide.py。
# 输入:无;Qwen/Qwen2.5-1.5B-Instruct、Qwen/Qwen2.5-3B-Instruct 第一次运行自动下载。
import copy, json, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def tool(name, desc, arg, arg_desc):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object",
                       "properties": {arg: {"type": "string",
                                            "description": arg_desc}},
                       "required": [arg]}}}

CALC = tool("calculator", "计算一个算术表达式,支持 + - * / ** 和括号",
            "expression", "例如 37*489")
CLEAR = [CALC, tool("search_handbook",
                    "在青禾科技员工手册里查规定,返回最相关的条目原文",
                    "query", "要查的关键词")]
VAGUE = [CALC, tool("search_handbook", "查东西", "query", "内容")]

QS = [("算术", "37×489 等于多少?"),
      ("手册", "青禾科技入职满 3 年的员工有几天年假?"),
      ("病假", "月薪 9000 元的员工请了 7 天病假,按手册超出部分"
               "少发多少钱?(按每月 21.75 个工作日算日薪)"),
      ("常识", "法国的首都是哪里?"),
      ("招呼", "你好,今天心情不错,跟我打个招呼吧。")]

def load(name):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.float16).to("cuda").eval()
    return tok, model

@torch.no_grad()
def next_probs(tok, model, text):
    ids = tok(text, return_tensors="pt").input_ids.to("cuda")
    logits = model(ids).logits[0, -1].float()
    return torch.softmax(logits, -1)

def prompt(tok, q, tools):
    return tok.apply_chat_template([{"role": "user", "content": q}],
                                   tools=tools, tokenize=False,
                                   add_generation_prompt=True)

def decide(name):
    tok, model = load(name)
    tc = tok.convert_tokens_to_ids("<tool_call>")
    print(f"\n== {name.split('/')[1]}")
    print("<tool_call> 的编号:", tc)
    print("下一个 token 是 <tool_call> 的概率")
    print(f"{'问题':4s} {'不给工具':>8s} {'清楚说明':>8s} {'模糊说明':>8s}  清楚时第1名")
    for tag, q in QS:
        row = []
        for tools in (None, CLEAR, VAGUE):
            p = next_probs(tok, model, prompt(tok, q, tools))
            row.append(p[tc].item())
            if tools is CLEAR:
                top = tok.decode([int(p.argmax())])
        print(f"{tag:4s} {row[0]:8.4f} {row[1]:8.4f} {row[2]:8.4f}  {top!r}")
    return tok, model

# ---------- 格式检查:和 tools_lib.py 的 run_tool 同样的写法 ----------
FUNCS = {"calculator": lambda expression: str(eval_safe(expression)),
         "search_handbook": lambda query: "(手册原文)"}

def eval_safe(s):
    import ast, operator as o
    ops = {ast.Add: o.add, ast.Sub: o.sub, ast.Mult: o.mul,
           ast.Div: o.truediv, ast.Pow: o.pow}
    def ev(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            return ops[type(n.op)](ev(n.left), ev(n.right))
        raise ValueError("不支持的写法")
    return ev(ast.parse(s, mode="eval").body)

def run_tool(text):
    try:
        call = json.loads(text)
    except json.JSONDecodeError:
        return "错误: 不是合法 JSON"
    name, args = call.get("name"), call.get("arguments")
    if name not in FUNCS:
        return f"错误: 没有叫 {name} 的工具"
    spec = next(t["function"]["parameters"] for t in CLEAR
                if t["function"]["name"] == name)
    if not isinstance(args, dict) or set(args) != set(spec["required"]) \
            or not all(isinstance(v, str) for v in args.values()):
        return f"错误: 参数应为 {spec['required']},且都是字符串"
    try:
        return FUNCS[name](**args)
    except Exception as e:
        return f"错误: {type(e).__name__}: {e}"

def check_demo():
    print("\n== 格式检查:几张写错的便条交给 run_tool")
    for s in ['{"name": "calculator", "arguments": {"expression": "37*489"}}',
              '{"name": "calculator", "arguments": {"expression": 37*489}}',
              '{"name": "calculator", "arguments": {"expression": 18093}}',
              '{"name": "calc", "arguments": {"expression": "37*489"}}',
              '{"name": "calculator", "arguments": {"expr": "37*489"}}',
              '{"name": "calculator", "arguments": {"expression": "37乘489"}}']:
        print(" ", s)
        print("   ->", run_tool(s))

# ---------- 约束解码:expression 参数只许出现数字和运算符 ----------
@torch.no_grad()
def constrained(tok, model, q, allow_chars="0123456789+-*/(). ", n=20):
    head = prompt(tok, q, CLEAR) + \
        '<tool_call>\n{"name": "calculator", "arguments": {"expression": "'
    vocab = tok.convert_ids_to_tokens(list(range(len(tok))))
    def fine(t):
        # 允许:全是数字和运算符的 token;或「数字运算符 + 引号开头的收尾」
        # 比如 '"}}' 这种,让模型能正常结束这个参数
        if not t:
            return False
        s = tok.convert_tokens_to_string([t])
        body = s.split('"')[0]
        return bool(s) and all(c in allow_chars for c in body)
    ok = [i for i, t in enumerate(vocab) if fine(t)]
    allowed = torch.full((model.config.vocab_size,), float("-inf"),
                         device="cuda")
    allowed[ok] = 0
    ids = tok(head, return_tensors="pt").input_ids.to("cuda")
    outs = {}
    for mode in ("不约束", "约束"):
        cur, text = ids, ""
        for _ in range(n):
            logits = model(cur).logits[0, -1].float()
            if mode == "约束":
                logits = logits + allowed[:logits.shape[0]]
            t = int(logits.argmax())
            piece = tok.decode([t])
            if '"' in piece:
                text += piece.split('"')[0]
                break
            text += piece
            cur = torch.cat([cur, torch.tensor([[t]], device="cuda")], 1)
        outs[mode] = text
    print(f"  问题: {q}")
    for mode, text in outs.items():
        print(f"   {mode}: expression = {text!r}")
        print("     ->", run_tool(json.dumps(
            {"name": "calculator", "arguments": {"expression": text}},
            ensure_ascii=False)))
    return len(ok)

if __name__ == "__main__":
    print("GPU:", torch.cuda.get_device_name(0))
    tok, model = decide("Qwen/Qwen2.5-1.5B-Instruct")
    check_demo()
    print("\n== 约束解码(1.5B):先写好便条开头,只生成 expression")
    for q in ["37×489 等于多少?", "一打鸡蛋 12 个,买 7 打一共几个?",
              "根号 2 乘以 3 等于多少?", "2 的 10 次方是多少?",
              "三十七乘以四百八十九是多少?"]:
        n_ok = constrained(tok, model, q)
    print("  允许的 token 数:", n_ok, "/", len(tok))
    del model; torch.cuda.empty_cache()
    decide("Qwen/Qwen2.5-3B-Instruct")
