# 对应文章:2.8 小节(约束解码演示里两条乘方表达式)。
# 来源:tool_decide.out 里约束解码的两条 expression 是在 eval_safe 补上乘方之前跑的;这里在 CPU 上用补好后的 run_tool 重算。
# 运行:python pow_check.py,CPU 上不到 1 秒;只用到 tool_decide.py 里的 run_tool,不加载模型。
# 输入:无;expression 字符串抄自 tool_decide.out。
import json, sys, types
sys.modules.setdefault("transformers", types.SimpleNamespace(
    AutoModelForCausalLM=None, AutoTokenizer=None))
from tool_decide import run_tool
for e in ["sqrt(2) * 3", "2**0.5 * 3", "2^10", "2**10"]:
    call = {"name": "calculator", "arguments": {"expression": e}}
    print(f"{e!r:16s} -> {run_tool(json.dumps(call))}")
