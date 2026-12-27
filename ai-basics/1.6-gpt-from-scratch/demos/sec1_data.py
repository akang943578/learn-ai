# 对应文章:第一节 1.2~1.5(字符表、encode/decode、训练集和验证集、get_batch)。
# 来源:文章正文里这几小节的 python 代码块,按出现顺序合在一起,只在开头补了 import torch。
# 运行:在 1.6-gpt-from-scratch 目录下,先 bash get_data.sh,再 python demos/sec1_data.py
# 输入:当前目录下的 input.txt。
import torch

text = open("input.txt").read()
chars = sorted(set(text))                        # 65 种不同的字符

print("字符种类", len(chars))
print(repr("".join(chars)))

stoi = {c: i for i, c in enumerate(chars)}       # 字符 -> 编号
itos = {i: c for c, i in stoi.items()}           # 编号 -> 字符
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

s = "First Citizen:"
ids = encode(s)
print("encode", ids)
print("decode", repr(decode(ids)))

data = torch.tensor(encode(text))
cut = int(len(data) * 0.9)                       # 和 1.1 一样:前 90% 训练,后 10% 验证
train, val = data[:cut], data[cut:]

print("data", data.shape, data.dtype)
print("训练", len(train), "验证", len(val), "合计", len(train) + len(val))

def get_batch(split, B, T, device="cpu", gen=None):
    d = train if split == "train" else val
    ix = torch.randint(len(d) - T - 1, (B,), generator=gen)
    x = torch.stack([d[i:i + T] for i in ix])            # 输入:一段 T 个字符
    y = torch.stack([d[i + 1:i + T + 1] for i in ix])    # 答案:每个位置的下一个字符
    return x.to(device), y.to(device)

g = torch.Generator().manual_seed(0)
x, y = get_batch("train", 2, 8, gen=g)
print("x", x.tolist()); print("y", y.tolist())
for i in range(2): print(repr(decode(x[i].tolist())), "->", repr(decode(y[i].tolist())))

x, y = get_batch("train", 64, 256)
print("正式批 x", tuple(x.shape), x.dtype, "y", tuple(y.shape), "题数", x.numel())

