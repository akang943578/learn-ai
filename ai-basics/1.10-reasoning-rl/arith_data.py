# 对应文章:第四节 4.1 小节(任务、字符表、题目划分、评分和测试)。
# 来源:写文章时的原始脚本;GPT 从 ../1.6-gpt-from-scratch/gpt_clean.py 导入,路径改成相对。
# 运行:被 arith_sft.py、arith_rl.py 导入,不单独运行。
# 输入:无。
import sys, os, random, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "1.6-gpt-from-scratch"))
from gpt_clean import GPT

CH = "0123456789+=\n"            # 13 个字符
stoi = {c: i for i, c in enumerate(CH)}
NL = stoi["\n"]
P = 6                              # 提示 "23+58=" 固定 6 个字符
R = 4                              # 回答最多 4 个字符(3 位数 + 换行)

def enc(s): return [stoi[c] for c in s]
def dec(ids): return "".join(CH[i] for i in ids)

def make_split(seed=0):
    allp = [(a, b) for a in range(10, 100) for b in range(10, 100)]
    random.Random(seed).shuffle(allp)
    return allp[:500], allp[500:2500], allp[2500:]   # 测试 / SFT 预热 / 之后用

def prompt_ids(ps):
    return torch.tensor([enc(f"{a}+{b}=") for a, b in ps])

def full_ids(ps):
    rows = []
    for a, b in ps:
        s = enc(f"{a}+{b}={a+b}\n")
        rows.append(s + [NL] * (P + R - len(s)))   # 补位用换行,损失里会被掩掉
    return torch.tensor(rows)

def ans_mask(ps):
    """只对 "=" 之后、到第一个换行(含)为止的字符算损失。"""
    m = torch.zeros(len(ps), P + R)
    for i, (a, b) in enumerate(ps):
        m[i, P: P + len(str(a + b)) + 1] = 1
    return m

def new_model():
    return GPT(len(CH), T=P + R, d=128, n_layer=3, n_head=4, p=0.0)

def sft_step(model, opt, ps):
    x = full_ids(ps); m = ans_mask(ps)
    logits, _ = model(x[:, :-1])
    lp = torch.log_softmax(logits, -1).gather(2, x[:, 1:, None])[..., 0]
    mk = m[:, 1:]
    loss = -(lp * mk).sum() / mk.sum()
    opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()

def is_correct(ids, a, b):
    s = dec(ids.tolist())
    return s.split("\n")[0] == str(a + b) and "\n" in s

@torch.no_grad()
def evaluate(model, ps):
    """贪心解码,返回 (总准确率, 有进位, 无进位)。"""
    model.eval()
    out = model.generate(prompt_ids(ps), R, temperature=1e-4)[:, P:]
    ok = [is_correct(out[i], a, b) for i, (a, b) in enumerate(ps)]
    cy = [(a % 10 + b % 10) >= 10 for a, b in ps]
    def avg(f): 
        v = [o for o, c in zip(ok, cy) if f(c)]
        return sum(v) / max(1, len(v))
    model.train()
    return sum(ok) / len(ok), avg(lambda c: c), avg(lambda c: not c)
