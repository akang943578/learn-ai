# 对应文章:5.2 一段真实的生成、5.3 四个温度、5.4 k = 1、5、65。
# 来源:文章第五节的 python 代码块,按顺序合在一起。只在开头补了 import、dev 和 ck 两个变量,计算逻辑没改。
# 运行:先训练出检查点(python train.py 5000 out),再在 1.6-gpt-from-scratch 目录下
#       PYTHONPATH=. python demos/sec5_generate.py out/model.pt
# 文章里的文字来自 Colab T4 上训练 5000 步的 model.pt;5.2「早停的模型」那段来自 2500 步那次的 best.pt。
# 检查点要和 dev 在同一种设备上保存(GPU 上训练的检查点就在 GPU 上读)。
import sys, torch
from data_clean import *
from gpt_clean import GPT
dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = sys.argv[1] if len(sys.argv) > 1 else "out/model.pt"

m = GPT(len(chars)).to(dev); m.load_state_dict(torch.load(ck)); m.eval()
ctx = torch.tensor([encode("ROMEO:\n")], device=dev)
def gen(n, t=1.0, k=None, seed=0, c=ctx):
    g = torch.Generator(device=dev).manual_seed(seed)
    return decode(m.generate(c, n, temperature=t, top_k=k, gen=g)[0].tolist())
print(gen(800))

print(gen(250, t=0.3))
print(gen(250, t=0.8))
print(gen(250, t=1.0))
print(gen(250, t=1.5))

print(gen(250, k=1))
print(gen(250, k=5))
print(gen(250, k=65))
