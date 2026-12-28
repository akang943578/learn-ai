# 对应文章:2.1 小节(不给工具直接问)、2.3 小节(模板渲染后的文本、一次完整往返)、2.5 小节(6 个问题)。
# 来源:写文章时的原始脚本;工具函数从同目录的 tools_lib.py 导入。
# 运行:colab run --gpu T4 colab_bundle.py(先 python make_bundle.py 生成),或在有 GPU 的机器上 python tools_min.py。
# 输入:docs/handbook.md;Qwen/Qwen2.5-1.5B-Instruct 第一次运行自动下载(约 3 GB)。
import json, re, sys, textwrap, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tools_lib import TOOLS, run_tool

NAME = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(NAME)
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(
    NAME, dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev)
LOG = []

def show(tag, s, w=60):
    print(f"[{tag}]")
    for line in s.split("\n"):
        print("\n".join(textwrap.wrap(line, w)) if line else "")
    LOG.append({"tag": tag, "text": s})

def generate(msgs, tools=None):
    text = tok.apply_chat_template(msgs, tools=tools, tokenize=False,
                                   add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to(dev)
    t0 = time.time()
    out = model.generate(**ids, max_new_tokens=300, do_sample=False)
    new = out[0, ids.input_ids.shape[1]:]
    s = tok.decode(new, skip_special_tokens=False).replace("<|im_end|>", "")
    return s.strip(), time.time() - t0, len(new)

# ---------- 核心:一次工具调用往返(文章 2.5 贴的就是这一段) ----------
def ask(question):
    msgs = [{"role": "user", "content": question}]
    reply, sec, n = generate(msgs, TOOLS)                       # 第 1 次生成
    calls = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", reply, re.S)
    if not calls:                                              # 没调工具,直接是回答
        return msgs + [{"role": "assistant", "content": reply}], [(sec, n)], reply
    parsed = []
    for c in calls:
        try:
            parsed.append(json.loads(c))                       # 校验 1:是不是合法 JSON
        except json.JSONDecodeError:
            parsed.append({"name": None, "arguments": None, "bad": c})
    msgs.append({"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": p} for p in parsed if "bad" not in p]})
    for p in parsed:                                           # 程序替模型执行
        result = "错误: 不是合法 JSON" if "bad" in p else run_tool(p)
        msgs.append({"role": "tool", "name": p.get("name"), "content": result})
    final, sec2, n2 = generate(msgs, TOOLS)                    # 第 2 次生成
    return msgs + [{"role": "assistant", "content": final}], [(sec, n), (sec2, n2)], reply

if __name__ == "__main__":
    print("model", NAME, "device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
    # ---------- 2.1:不给工具,直接问 ----------
    for q in ["37×489 等于多少?只回答数字。", "4821×0.137 等于多少?只回答数字。",
              "今天是几年几月几号?"]:
        r, sec, n = generate([{"role": "user", "content": q}])
        show(f"无工具 Q: {q}", r)
    print("真值 37*489 =", 37 * 489, " 4821*0.137 =", round(4821 * 0.137, 6))

    # ---------- 2.3:模板把工具说明渲染成什么文本 ----------
    text = tok.apply_chat_template([{"role": "user", "content": "37×489 等于多少?"}],
                                   tools=TOOLS, tokenize=False, add_generation_prompt=True)
    show("模板渲染后的提示词", text)
    plain = tok.apply_chat_template([{"role": "user", "content": "37×489 等于多少?"}],
                                    tokenize=False, add_generation_prompt=True)
    print("token 数: 带工具说明", len(tok(text).input_ids), " 不带", len(tok(plain).input_ids))

    # ---------- 2.5:带工具问 6 个问题 ----------
    QS = ["37×489 等于多少?",
          "4821×0.137 等于多少?",
          "青禾科技入职满 3 年的员工有几天年假?",
          "你好,今天心情不错,跟我打个招呼吧。",
          "今天是几年几月几号?",
          "月薪 9000 元的员工请了 7 天病假,按手册超出部分少发多少钱?(按每月 21.75 个工作日算日薪)"]
    for i, q in enumerate(QS):
        msgs, times, raw = ask(q)
        print(f"\n========== 问题 {i + 1} ==========")
        for m in msgs:
            body = m.get("content") or json.dumps(m.get("tool_calls"), ensure_ascii=False)
            show(m["role"], body)
        print("生成耗时(秒, 新 token 数):", [(round(s, 2), n) for s, n in times])
        show("第 1 次生成的原文", raw)
    json.dump(LOG, open("tools_min_log.json", "w"), ensure_ascii=False, indent=1)
