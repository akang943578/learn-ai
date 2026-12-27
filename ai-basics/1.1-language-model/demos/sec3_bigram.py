# 对应文章:第三节「动手:用 40 行代码做一个 bigram 语言模型」。
# 来源:文章第三节的代码块,原样(和写文章时的原始脚本 code1.py 逐字一致)。
# 运行:在 1.1-language-model 目录下先 bash get_data.sh,再 python demos/sec3_bigram.py
# 输入:input.txt。几秒钟跑完。
import torch, math
text = open('input.txt').read()
chars = sorted(set(text))                      # 65 种不同的字符
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
data = torch.tensor([stoi[c] for c in text])
cut = int(len(data) * 0.9)
train, test = data[:cut], data[cut:]
V = len(chars)

pairs = train[:-1] * V + train[1:]             # 把每个 (a, b) 编成一个数 a*65+b
counts = torch.bincount(pairs, minlength=V * V).view(V, V).float()   # counts[a][b]: a 后面出现 b 的次数

probs = (counts + 1) / (counts + 1).sum(1, keepdim=True)   # 每行加 1 再归一化
nll = -torch.log(probs[test[:-1], test[1:]]).mean()
print('测试集平均损失', nll.item(), '困惑度', math.exp(nll.item()))

g = torch.Generator().manual_seed(7)
out = [stoi['T']]
for _ in range(200):
    nxt = torch.multinomial(probs[out[-1]], 1, generator=g).item()
    out.append(nxt)
print(''.join(itos[i] for i in out))
