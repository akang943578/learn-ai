# 对应文章:2.5 小节(两个工具 calculator、search_handbook 和它们的说明)、2.6 小节(参数校验)。
# 来源:写文章时的原始脚本。
# 运行:被 tools_min.py 导入,不单独运行。
# 输入:docs/handbook.md(青禾科技手册,和本脚本同目录下的 docs 文件夹)。
import ast, json, operator, os, re

# ---------- 工具一:计算器。只认数字和 + - * / ** ( ),不用 eval ----------
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow,
       ast.USub: operator.neg, ast.UAdd: operator.pos}

def _ev(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        a, b = _ev(node.left), _ev(node.right)
        if isinstance(node.op, ast.Pow) and abs(b) > 100:
            raise ValueError("指数太大")
        return OPS[type(node.op)](a, b)
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_ev(node.operand))
    raise ValueError(f"不支持的写法: {ast.dump(node)[:40]}")

def calculator(expression):
    expr = expression.replace("×", "*").replace("÷", "/")
    v = _ev(ast.parse(expr, mode="eval").body)
    return str(round(v, 10))

# ---------- 工具二:查手册。按「## 」切成条目,数两个字的片段重合多少 ----------
HERE = os.path.dirname(os.path.abspath(__file__))
def load_handbook(path=os.path.join(HERE, "docs", "handbook.md")):
    text = open(path, encoding="utf-8").read()
    return [b.strip() for b in re.split(r"\n(?=## )", text) if b.startswith("## ")]

ENTRIES = None
def _grams(s):
    s = re.sub(r"\s+", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)}

def search_handbook(query, top_k=2):
    global ENTRIES
    if ENTRIES is None:
        ENTRIES = load_handbook()
    q = _grams(query)
    scored = sorted(ENTRIES, key=lambda e: -len(q & _grams(e)))
    return "\n\n".join(scored[:top_k])

# ---------- 工具说明:按 JSON Schema 写,交给 chat template 的 tools 参数 ----------
TOOLS = [
    {"type": "function", "function": {
        "name": "calculator",
        "description": "计算一个算术表达式,支持 + - * / ** 和括号",
        "parameters": {"type": "object",
                       "properties": {"expression": {"type": "string",
                                      "description": "例如 37*489"}},
                       "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "search_handbook",
        "description": "在青禾科技员工手册里查规定,返回最相关的条目原文",
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string",
                                      "description": "要查的关键词"}},
                       "required": ["query"]}}},
]
FUNCS = {"calculator": calculator, "search_handbook": search_handbook}

def run_tool(call):
    """call 是模型写的 {"name":..., "arguments":{...}};先校验,再执行。
    出错时返回以「错误:」开头的字符串,交回给模型,不让程序崩掉。"""
    name, args = call.get("name"), call.get("arguments")
    if name not in FUNCS:
        return f"错误: 没有叫 {name} 的工具"
    if not isinstance(args, dict):
        return "错误: arguments 必须是一个 JSON 对象"
    spec = next(t["function"]["parameters"] for t in TOOLS
                if t["function"]["name"] == name)
    if set(args) != set(spec["required"]) or \
            not all(isinstance(v, str) for v in args.values()):
        return f"错误: 参数应为 {spec['required']},且都是字符串"
    try:
        return FUNCS[name](**args)
    except Exception as e:
        return f"错误: {type(e).__name__}: {e}"
