# 对应文章:第二节「40 行代码」,最小版 BPE(train / encode / decode)。
# 来源:文章第二节的代码块,原样。写文章时实际跑实验的原始脚本只多一个 verbose 参数和注释措辞不同,计算逻辑相同。
# 运行:被 demos 里的脚本 import,自己不打印东西。
from collections import Counter

def get_pair_counts(ids):
    return Counter(zip(ids, ids[1:]))            # 统计每一对相邻 token 出现的次数

def merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id); i += 2           # 把这一对换成新编号
        else:
            out.append(ids[i]); i += 1
    return out

def train(text, vocab_size):
    ids = list(text.encode("utf-8"))             # 起点:每个字节一个 token(编号 0..255)
    merges = {}                                  # (a, b) -> 新 token 的编号
    for new_id in range(256, vocab_size):
        counts = get_pair_counts(ids)
        if not counts: break
        pair = counts.most_common(1)[0][0]       # 出现次数最多的相邻对
        ids = merge(ids, pair, new_id)
        merges[pair] = new_id
    return merges

def encode(text, merges):
    ids = list(text.encode("utf-8"))
    while len(ids) >= 2:
        counts = get_pair_counts(ids)
        pair = min(counts, key=lambda p: merges.get(p, float("inf")))   # 选最早学到的合并
        if pair not in merges: break
        ids = merge(ids, pair, merges[pair])
    return ids

def decode(ids, merges):
    vocab = {i: bytes([i]) for i in range(256)}
    for (a, b), i in merges.items(): vocab[i] = vocab[a] + vocab[b]
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")
