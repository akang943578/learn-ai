# 对应文章:2.6 小节「小实验:std 0.02 和 PyTorch 默认初始化」第二个代码块。
# 来源:原始脚本 exp_b2.py,原样。
# 运行:在 1.6-gpt-from-scratch 目录下先 bash get_data.sh,再 PYTHONPATH=. python demos/sec2_6_init_argmax.py
"""补充:默认初始化下,模型最想输出的字符是不是就是输入字符本身。"""
import torch
from data_clean import get_batch
from gpt_clean import GPT
orig = GPT._init
gb = torch.Generator().manual_seed(123)
xb, yb = get_batch("train", 8, 256, gen=gb)
for tag in ("std0.02", "默认"):
    if tag == "默认": GPT._init = lambda self, mod: None
    torch.manual_seed(1337); m = GPT(65).eval(); GPT._init = orig
    with torch.no_grad():
        lg, l = m(xb, yb)
    top = lg.argmax(-1)
    print(tag, "损失", round(l.item(), 4), "第一名就是输入字符本身的比例", round((top == xb).float().mean().item(), 4),
          "第一名等于正确答案的比例", round((top == yb).float().mean().item(), 4))
    print("   输入字符自己那一项的分数平均", round(lg.gather(-1, xb[..., None]).mean().item(), 2),
          " 全部分数平均", round(lg.mean().item(), 2))
