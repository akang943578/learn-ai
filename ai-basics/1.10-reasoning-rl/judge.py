# 对应文章:第三节 3.4 小节的判分程序和 3.5 小节四份回答的优势。
# 来源:写文章时的原始脚本,原样。
# 运行:在 ai-basics/1.10-reasoning-rl 下 python judge.py
# 输入:无,只用 numpy,不到 1 秒。
import re
import numpy as np

def judge(text, answer):
    """格式分: 有 <think>...</think>; 准确分: 标签后的最后一个数等于答案"""
    m = re.search(r"<think>.*?</think>(.*)", text, re.S)
    fmt = 1 if m else 0
    tail = m.group(1) if m else text
    nums = re.findall(r"-?\d+", tail)
    acc = 1 if nums and int(nums[-1]) == answer else 0
    return fmt, acc

group = [
    "<think>17+20=37, 37+5=42</think> 答案 42",
    "<think>大概是 41 吧</think> 答案 41",
    "答案 42",
    "<think>7+5=12, 写 2 进 1, 1+2+1=4</think> 答案 42",
]
r = []
for i, g in enumerate(group, 1):
    f, a = judge(g, 42)
    r.append(f + a)
    print(f"回答{i}: 格式 {f} 准确 {a} 奖励 {f + a}")
r = np.array(r, float)
adv = (r - r.mean()) / r.std()
print("组平均", r.mean(), "标准差", round(r.std(), 3))
print("优势", np.round(adv, 3))
