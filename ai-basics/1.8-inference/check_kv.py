# 对应文章:第三节 3.5 小节,有缓存和没缓存逐字相同吗。
# 来源:写文章时的原始脚本,原样。
# 运行:在 ai-basics/1.8-inference 下 bash ../1.6-gpt-from-scratch/get_data.sh 后 PYTHONPATH=../1.6-gpt-from-scratch python check_kv.py
# 输入:input.txt(只用来建 65 个字符的字符表);约 30 秒。
# 正确性检查:同一个随机初始化的模型,贪心生成 200 个字符,有缓存和没缓存逐字相同吗?
import torch, torch.nn.functional as F
from gpt_kv import GPTKV

text = open("input.txt").read()
chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]; decode = lambda ids: "".join(chars[i] for i in ids)

torch.manual_seed(0)
m = GPTKV(65).eval()                             # 1.6 的配置:T=256, d=384, 6 层, 6 头
start = torch.tensor([encode("ROMEO:\n")])
n = 200

with torch.no_grad():
    # 1) 不缓存:每步把整段喂进去(和 1.6 的 generate 一样),取最大分数(贪心)
    idx, ref = start, []
    for _ in range(n):
        lg, _ = m(idx[:, -m.T:])
        ref.append(lg[:, -1, :])
        idx = torch.cat([idx, lg[:, -1, :].argmax(-1, keepdim=True)], dim=1)
    out_plain = idx
    # 2) 有缓存:开头算一次,之后每步只喂 1 个字符
    lg, caches = m.forward_kv(start, [None] * 6)
    idx, got = start, []
    for _ in range(n):
        got.append(lg[:, -1, :])
        nxt = lg[:, -1, :].argmax(-1, keepdim=True)
        idx = torch.cat([idx, nxt], dim=1)
        lg, caches = m.forward_kv(nxt, caches)
    out_kv = idx

diff = torch.stack([(a - b).abs().max() for a, b in zip(ref, got)])
print("生成的字符相同:", torch.equal(out_plain, out_kv), " 长度", out_kv.shape[1])
print("前 60 个字符:", repr(decode(out_kv[0, :60].tolist())))
print("200 步里 logits 的最大差: %.2e" % diff.max().item(), " 平均每步最大差: %.2e" % diff.mean().item())
print("缓存形状(第 1 块的 K):", tuple(caches[0][0].shape))
# 3) generate_kv 用 top_k=1 也是贪心,和上面一致
g = m.generate_kv(start, n, top_k=1, gen=torch.Generator().manual_seed(0))
g0 = m.generate(start, n, top_k=1, gen=torch.Generator().manual_seed(0))
print("generate_kv 与 generate(top_k=1)相同:", torch.equal(g, g0), torch.equal(g, out_kv))
# 4) 按温度 1.0 随机抽样,同一个种子,两种写法也一样吗
s1 = m.generate(start, n, gen=torch.Generator().manual_seed(1))
s2 = m.generate_kv(start, n, gen=torch.Generator().manual_seed(1))
print("温度 1.0 随机抽样(种子 1)相同:", torch.equal(s1, s2))
