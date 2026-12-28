# 对应文章:第三节 3.1 小节,前面字符的 k 为什么不会变;3.3 小节,缓存放在哪个设备上。
# 来源:写文章时的原始脚本,原样。
# 运行:在 ai-basics/1.8-inference 下 bash ../1.6-gpt-from-scratch/get_data.sh 后 PYTHONPATH=../1.6-gpt-from-scratch python demos/kv_same.py
# 输入:input.txt(只用来建 65 个字符的字符表);几秒。
# 不带缓存,分别喂 'R'、'RO'、'ROM'、'ROME',看第 1 层和第 6 层里位置 0 的 k 每一步是否相同。
import os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # 为了 import 上一层的 gpt_kv.py
from gpt_kv import GPTKV

text = open("input.txt").read()
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}

torch.manual_seed(0)
m = GPTKV(65).eval()                             # 1.6 的配置:T=256, d=384, 6 层, 6 头,随机初始化
D = 384
ks = {}                                          # 第几层 -> 这一层所有位置的 k,形状 (长度, 384)
for i, b in enumerate(m.blocks):                 # qkv 层的输出按列切成 q、k、v,中间 384 列是 k
    b.attn.qkv.register_forward_hook(lambda mod, inp, out, i=i: ks.__setitem__(i, out[0, :, D:2 * D]))

def k_pos0(s):
    with torch.no_grad():
        m(torch.tensor([[stoi[c] for c in s]]))  # 不带缓存,整段喂进去
    return {i: ks[i][0].clone() for i in ks}     # 每层位置 0 的 k

base = k_pos0("R")
for s in ["R", "RO", "ROM", "ROME"]:
    k = k_pos0(s)
    diff = max((k[i] - base[i]).abs().max().item() for i in k)
    print(f"喂 {s!r:7} 第1层 k[0][:4] = {[round(x, 4) for x in k[0][:4].tolist()]}"
          f"  第6层 k[0][:4] = {[round(x, 4) for x in k[5][:4].tolist()]}  6 层全部 384 个数和第 1 步的最大差 {diff:.1e}")

k = k_pos0("JOME")                               # 对照:把位置 0 的 'R' 换成 'J'
diff = max((k[i] - base[i]).abs().max().item() for i in k)
print(f"喂 'JOME'  第1层 k[0][:4] = {[round(x, 4) for x in k[0][:4].tolist()]}"
      f"  第6层 k[0][:4] = {[round(x, 4) for x in k[5][:4].tolist()]}  和 'R' 的最大差 {diff:.1e}")

with torch.no_grad():                            # 缓存放在哪:用 gpt_kv.py 带缓存地喂 'ROME',看缓存里 k 的设备
    _, caches = m.forward_kv(torch.tensor([[stoi[c] for c in "ROME"]]), [None] * 6)
print("模型权重所在设备:", m.wte.weight.device, " 第 1 层缓存里 k 的设备:", caches[0][0].device, " 形状:", tuple(caches[0][0].shape))
