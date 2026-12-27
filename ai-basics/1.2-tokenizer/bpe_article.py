# 对应文章:第四节「预切分」里贴出的 train 函数,以及文章没贴出的 merge_word、encode_chunk、encode、decode。
# 来源:写文章时整理出的文章版脚本 bpe_article.py,原样。和 bpe2.py 只差注释。
# 运行:被 demos/check_article_snippets.py import。需要第三方包 regex。
import regex as re                       # 标准库的 re 不支持 \p{L},要用第三方的 regex
from collections import Counter

# GPT-2 用的预切分规则:先把文本切成"词块",合并只在词块内部发生
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def merge_word(w, pair, new_id):
    out, i = [], 0
    while i < len(w):
        if i < len(w) - 1 and w[i] == pair[0] and w[i + 1] == pair[1]:
            out.append(new_id); i += 2
        else:
            out.append(w[i]); i += 1
    return tuple(out)

def train(text, vocab_size):
    chunks = Counter(re.findall(PAT, text))                            # 每种词块出现几次
    words = {tuple(c.encode("utf-8")): n for c, n in chunks.items()}   # 词块 -> 字节序列
    merges = {}
    for new_id in range(256, vocab_size):
        pairs = Counter()
        for w, n in words.items():
            for p in zip(w, w[1:]): pairs[p] += n                      # 相邻对,按词块出现次数加权
        if not pairs: break
        best = max(pairs, key=lambda p: (pairs[p], p))                 # 次数最多;并列时取编号大的
        merges[best] = new_id
        words = {merge_word(w, best, new_id): n for w, n in words.items()}
    return merges

def encode_chunk(ids, merges):
    ids = tuple(ids)
    while len(ids) >= 2:
        pair = min(zip(ids, ids[1:]), key=lambda p: merges.get(p, float("inf")))   # 选最早学到的合并
        if pair not in merges: break
        ids = merge_word(ids, pair, merges[pair])
    return ids

def encode(text, merges):
    out = []
    for c in re.findall(PAT, text): out.extend(encode_chunk(c.encode("utf-8"), merges))
    return out

def vocab_of(merges):
    v = {i: bytes([i]) for i in range(256)}
    for (a, b), i in merges.items(): v[i] = v[a] + v[b]
    return v

def decode(ids, merges):
    v = vocab_of(merges)
    return b"".join(v[i] for i in ids).decode("utf-8", errors="replace")
