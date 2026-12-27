# 对应文章:第三节「完整代码」(skip-gram 加负采样,在 text8 前 200 万词上训练 2 轮)。
# 来源:原始脚本 emb_article.py,原样。和文章代码块相比只多了开头一行设种子(文章写在 import 那一行)和末尾的 __main__ 打印部分。
# 运行:在 1.3-embedding 目录下先 bash get_data.sh,再 python skipgram.py
# 输入:text8。2 核 CPU 上约 7 分钟。输出 article_W.npy(训练好的嵌入矩阵,demos/sec5_eval_questions.py 要用)。
import torch; torch.manual_seed(0); torch.set_num_threads(1)
import torch
import torch.nn as nn, torch.nn.functional as F, numpy as np
from collections import Counter

# ---------- 1. 数据:text8,英文维基百科前 1 亿字符,只有小写字母和空格 ----------
words = open("text8").read().split()[:2_000_000]          # 先取前 200 万个词
cnt = Counter(words)
vocab = [w for w, c in cnt.most_common() if c >= 5]       # 出现不到 5 次的词扔掉
w2i = {w: i for i, w in enumerate(vocab)}
ids = np.array([w2i[w] for w in words if w in w2i])       # 每个词换成编号

# ---------- 2. 造训练对:(中心词, 它旁边 5 个词以内的某个词) ----------
def make_pairs(ids, window=5):
    centers, contexts = [], []
    for off in range(1, window + 1):
        centers.append(ids[:-off]); contexts.append(ids[off:])
        centers.append(ids[off:]);  contexts.append(ids[:-off])
    c, x = np.concatenate(centers), np.concatenate(contexts)
    p = np.random.default_rng(0).permutation(len(c))
    return torch.from_numpy(c[p]), torch.from_numpy(x[p])
centers, contexts = make_pairs(ids)

# ---------- 3. 模型:两张表,一张当"中心词",一张当"上下文" ----------
class SkipGram(nn.Module):
    def __init__(self, V, d):
        super().__init__()
        self.inp = nn.Embedding(V, d)       # 训练完我们要的嵌入就是它
        self.out = nn.Embedding(V, d)
        nn.init.uniform_(self.inp.weight, -0.5 / d, 0.5 / d); nn.init.zeros_(self.out.weight)
    def forward(self, c, pos, neg):
        v = self.inp(c)                                              # (B, d)
        pos_score = (v * self.out(pos)).sum(-1)                      # 真实搭配:分数应该高
        neg_score = torch.bmm(self.out(neg), v.unsqueeze(2)).squeeze(2)   # 随机词:分数应该低
        return -(F.logsigmoid(pos_score).mean() + F.logsigmoid(-neg_score).sum(1).mean())

# ---------- 4. 训练 ----------
freq = np.array([cnt[w] for w in vocab], dtype=np.float64)
p_neg = torch.tensor(freq ** 0.75); p_neg /= p_neg.sum()     # 负采样:常见词多抽一点,但不要太多
model = SkipGram(len(vocab), 64)
opt = torch.optim.Adam(model.parameters(), lr=0.003)
B, K = 4096, 5
for epoch in range(2):
    for i in range(0, len(centers), B):
        c, x = centers[i:i + B], contexts[i:i + B]
        neg = torch.multinomial(p_neg, len(c) * K, replacement=True).view(len(c), K)
        loss = model(c, x, neg)
        opt.zero_grad(); loss.backward(); opt.step()

# ---------- 5. 用:找最近邻 ----------
W = model.inp.weight.detach().numpy()
Wn = W / np.linalg.norm(W, axis=1, keepdims=True)            # 每行除以自己的长度,点积就等于余弦
def neighbors(word, k=6):
    s = Wn @ Wn[w2i[word]]
    return [(vocab[j], round(float(s[j]), 2)) for j in np.argsort(-s)[1:k + 1]]

if __name__ == "__main__":
    print("词表", len(vocab), "训练对", len(centers), "最后损失", round(float(loss), 3))
    for w in ["king", "france", "monday", "one"]: print(w, neighbors(w))
    np.save("article_W.npy", W)
