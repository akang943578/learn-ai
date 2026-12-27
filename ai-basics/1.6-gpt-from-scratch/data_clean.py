import torch

text = open("input.txt").read()
chars = sorted(set(text))                        # 65 种不同的字符
stoi = {c: i for i, c in enumerate(chars)}       # 字符 -> 编号
itos = {i: c for c, i in stoi.items()}           # 编号 -> 字符
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

data = torch.tensor(encode(text))
cut = int(len(data) * 0.9)                       # 和 1.1 一样:前 90% 训练,后 10% 验证
train, val = data[:cut], data[cut:]


def get_batch(split, B, T, device="cpu", gen=None):
    d = train if split == "train" else val
    ix = torch.randint(len(d) - T - 1, (B,), generator=gen)
    x = torch.stack([d[i:i + T] for i in ix])            # 输入:一段 T 个字符
    y = torch.stack([d[i + 1:i + T + 1] for i in ix])    # 答案:每个位置的下一个字符
    return x.to(device), y.to(device)
