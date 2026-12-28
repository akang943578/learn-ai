# 对应文章:第三节 3.1 小节「E 在一层里做了什么」。
# 来源:写文章时的原始脚本,原样。
# 运行:在 ai-basics/1.8-inference 下 bash ../1.6-gpt-from-scratch/get_data.sh 后 PYTHONPATH=../1.6-gpt-from-scratch python demos/kv_one_step.py
# 输入:input.txt(只用来建 65 个字符的字符表);几秒。
# 带缓存先喂 'ROM',再喂 'E':看第 1 层第 1 个头里 E 对 R、O、M、E 的注意力权重,缓存长度怎么变,R、O、M 的 k、v 变没变。
import math, os, sys, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # 为了 import 上一层的 gpt_kv.py
from gpt_kv import GPTKV

text = open("input.txt").read()
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}

torch.manual_seed(0)
m = GPTKV(65).eval()                             # 1.6 的配置:T=256, d=384, 6 层, 6 头,随机初始化
D, H = 384, 6
with torch.no_grad():
    _, c3 = m.forward_kv(torch.tensor([[stoi[c] for c in "ROM"]]), [None] * 6)   # 先喂 'ROM',缓存里 3 个位置
    print("喂 E 之前,第 1 层缓存里 k 的形状:", tuple(c3[0][0].shape))

    # 手动走一遍第 1 层的注意力,只为了看 E 的权重(和 gpt_kv.py 的 attn_kv 同样的算法)
    e = torch.tensor([[stoi["E"]]])
    x = m.wte(e) + m.wpe(torch.tensor([3]))      # E 在位置 3
    at = m.blocks[0].attn
    q, k, v = at.qkv(m.blocks[0].ln1(x)).split(D, dim=2)
    q, k = [t.view(1, 1, H, D // H).transpose(1, 2) for t in (q, k)]
    K = torch.cat([c3[0][0], k], dim=2)          # 缓存里 R、O、M 的 k,后面接上 E 的 k
    w = F.softmax((q @ K.transpose(-2, -1)) / math.sqrt(D // H), dim=-1)[0, 0, 0]   # 第 1 个头
    print("第 1 层第 1 个头,E 对 R、O、M、E 的权重:", [round(t, 4) for t in w.tolist()], " 和:", round(w.sum().item(), 4))

    logits, c4 = m.forward_kv(e, c3)             # 正式喂 'E'
    print("喂 E 之后,第 1 层缓存里 k 的形状:", tuple(c4[0][0].shape))
    same = all(torch.equal(a[0][:, :, :3], b[0]) and torch.equal(a[1][:, :, :3], b[1]) for a, b in zip(c4, c3))
    print("6 层缓存里 R、O、M 的 k、v 和喂 E 之前逐个相等:", same)
    print("输出分数的形状:", tuple(logits.shape))
