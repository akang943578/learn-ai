# 对应文章:第六节「完整代码」。文章里的 67 行就是这个文件(不算本文件头和下面注明的改动)。
# 来源:原始脚本 gpt2_mini.py。唯一改动:load_gpt2 的默认路径原来写死成本机的 model.safetensors,
#       改成 path=None 时用 huggingface_hub 下载 Hugging Face 上的 gpt2 权重(约 550 MB,有缓存直接用)。模型部分一字未改。
# 运行:被 demos/sec6_*.py import;单独用:PYTHONPATH=. python -c "from gpt2_mini import load_gpt2; print(load_gpt2())"
import math, torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import load_file

class Attn(nn.Module):                        # 多头因果自注意力(1.4)
    def __init__(s, d=768, h=12):
        super().__init__()
        s.h = h
        s.qkv = nn.Linear(d, 3 * d)           # 一次算出 Q、K、V
        s.out = nn.Linear(d, d)               # W_O:把各头拼起来再混合
    def forward(s, x):
        B, T, D = x.shape
        q, k, v = s.qkv(x).split(D, dim=-1)
        # (B,T,D) -> (B,头,T,每头64维)
        q, k, v = [t.view(B, T, s.h, D // s.h).transpose(1, 2)
                   for t in (q, k, v)]
        a = q @ k.transpose(-2, -1) / math.sqrt(D // s.h)
        m = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        a = a.masked_fill(m, float("-inf"))   # 因果掩码:看不到后面
        o = F.softmax(a, dim=-1) @ v          # 加权平均
        return s.out(o.transpose(1, 2).reshape(B, T, D))

class MLP(nn.Module):                         # 前馈层:768 -> 3072 -> 768
    def __init__(s, d=768):
        super().__init__()
        s.up, s.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
    def forward(s, x):                        # GPT-2 用 GELU 的 tanh 近似
        return s.down(F.gelu(s.up(x), approximate="tanh"))

class Block(nn.Module):                       # Pre-LN:先 LN,再算,再加回
    def __init__(s, d=768):
        super().__init__()
        s.ln1, s.attn = nn.LayerNorm(d), Attn(d)
        s.ln2, s.mlp = nn.LayerNorm(d), MLP(d)
    def forward(s, x):
        x = x + s.attn(s.ln1(x))              # 残差:注意力的结果加回去
        x = x + s.mlp(s.ln2(x))               # 残差:前馈层的结果加回去
        return x

class GPT2(nn.Module):
    def __init__(s, V=50257, P=1024, d=768, L=12):
        super().__init__()
        s.wte, s.wpe = nn.Embedding(V, d), nn.Embedding(P, d)
        s.blocks = nn.ModuleList(Block(d) for _ in range(L))
        s.ln_f = nn.LayerNorm(d)
    def forward(s, idx):                      # idx: (B,T) 的 token id
        pos = torch.arange(idx.shape[1])
        x = s.wte(idx) + s.wpe(pos)           # 词向量 + 位置向量
        for b in s.blocks:
            x = b(x)
        return s.ln_f(x) @ s.wte.weight.T     # 共享词向量表,得到 50257 个分数

def load_gpt2(path=None):
    if path is None:                          # 整理时加:默认从 Hugging Face 下载 GPT-2 权重(有缓存直接用)
        from huggingface_hub import hf_hub_download
        path = hf_hub_download("gpt2", "model.safetensors")
    sd, m = load_file(path), GPT2()
    ren = {"ln_1": "ln1", "ln_2": "ln2", "attn.c_attn": "attn.qkv",
           "attn.c_proj": "attn.out", "mlp.c_fc": "mlp.up",
           "mlp.c_proj": "mlp.down", "h.": "blocks."}
    new = {}
    for k, v in sd.items():
        if k.endswith(".attn.bias"):          # 掩码模板,不是参数
            continue
        if k.startswith("h.") and v.dim() == 2:  # 块里的矩阵
            v = v.T                           # HF 的 Conv1D 是 (in,out),Linear 要 (out,in)
        for a, b in ren.items():
            k = k.replace(a, b)
        new[k] = v
    m.load_state_dict(new)                    # 名字和形状必须一一对上
    return m.eval()
