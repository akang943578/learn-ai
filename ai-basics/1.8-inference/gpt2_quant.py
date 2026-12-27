# 对应文章:第四节 4.4 小节,把 GPT-2 的线性层假量化后算困惑度。
# 来源:写文章时的原始脚本;删了 HF_HUB_OFFLINE 一行,input.txt 改成读当前目录。
# 运行:在 ai-basics/1.8-inference 下 bash ../1.6-gpt-from-scratch/get_data.sh 后 python gpt2_quant.py
# 输入:gpt2 权重、input.txt;约 2 分钟。
import os, time, math, copy
import torch, transformers
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
torch.manual_seed(0)
torch.set_num_threads(2)
print("torch", torch.__version__, "transformers", transformers.__version__)

tok = GPT2TokenizerFast.from_pretrained("gpt2")
base = GPT2LMHeadModel.from_pretrained("gpt2", dtype=torch.float32).eval()
print("总参数", sum(p.numel() for p in base.parameters()))

# GPT-2 的线性层是 transformers 的 Conv1D: y = x @ W + b, W 形状 (输入, 输出)
Conv1D = transformers.pytorch_utils.Conv1D
lin = [(n, m) for n, m in base.named_modules() if isinstance(m, Conv1D)]
nlin = sum(m.weight.numel() for _, m in lin)
print("Conv1D 层数", len(lin), "权重个数", nlin)
print("例子", lin[0][0], tuple(lin[0][1].weight.shape), lin[1][0], tuple(lin[1][1].weight.shape),
      lin[2][0], tuple(lin[2][1].weight.shape), lin[3][0], tuple(lin[3][1].weight.shape))
print("lm_head 与 wte 共享权重:", base.lm_head.weight.data_ptr() == base.transformer.wte.weight.data_ptr())

def fq_tensor(W, bits):
    qmax = 2 ** (bits - 1) - 1
    s = W.abs().max() / qmax
    return (torch.round(W / s).clamp(-qmax, qmax) * s), 1

def fq_channel(W, bits):
    # 每个输出通道 = W 的一列 (Conv1D 权重是 (输入, 输出))
    qmax = 2 ** (bits - 1) - 1
    s = W.abs().amax(dim=0, keepdim=True) / qmax
    return (torch.round(W / s).clamp(-qmax, qmax) * s), W.shape[1]

def fq_group(W, bits, g=128):
    # 每一列沿输入方向每 g 个数一组, 每组一个缩放系数
    qmax = 2 ** (bits - 1) - 1
    i, o = W.shape
    assert i % g == 0
    Wg = W.reshape(i // g, g, o)
    s = Wg.abs().amax(dim=1, keepdim=True) / qmax
    return (torch.round(Wg / s).clamp(-qmax, qmax) * s).reshape(i, o), (i // g) * o

def quantize(model, fn, bits):
    m = copy.deepcopy(model)
    nscale = 0; err = 0.0
    with torch.no_grad():
        for n, mod in m.named_modules():
            if isinstance(mod, Conv1D):
                W = mod.weight.data
                Wq, k = fn(W, bits)
                err += (Wq - W).pow(2).sum().item()
                mod.weight.data = Wq
                nscale += k
    return m, nscale, err

text = open("input.txt").read()[:10000]
ids = tok(text, return_tensors="pt").input_ids[0]
print("文本字符数", len(text), "token 数", len(ids))
chunks = [ids[i:i + 1024] for i in range(0, len(ids), 1024)]
print("段数", len(chunks), "每段长度", [len(c) for c in chunks])

def ppl(m):
    tot, n = 0.0, 0
    with torch.no_grad():
        for c in chunks:
            if len(c) < 2: continue
            loss = m(c[None], labels=c[None]).loss.item()
            tot += loss * (len(c) - 1); n += len(c) - 1
    return math.exp(tot / n), tot / n

prompt = "ROMEO:\nI will"
pids = tok(prompt, return_tensors="pt").input_ids
def gen(m):
    with torch.no_grad():
        out = m.generate(pids, max_new_tokens=30, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, pids.shape[1]:])

def timeit(m):
    with torch.no_grad():
        m(chunks[0][None])
        t = time.perf_counter()
        for _ in range(3): m(chunks[0][None])
    return (time.perf_counter() - t) / 3

nother = sum(p.numel() for p in base.parameters()) - nlin
print("非 Conv1D 参数个数(wte、wpe、LayerNorm、偏置)", nother)
Wsq = sum(m.weight.pow(2).sum().item() for _, m in lin)

cfgs = [("float32", None, 32), ("int8 按通道", fq_channel, 8), ("int4 按组(128)", fq_group, 4),
        ("int4 按通道", fq_channel, 4), ("int4 按张量", fq_tensor, 4)]
for name, fn, bits in cfgs:
    if fn is None:
        m, nscale, err = base, 0, 0.0
    else:
        m, nscale, err = quantize(base, fn, bits)
    p, l = ppl(m)
    # 推算存储: 线性层权重按 bits 位, 每个缩放系数按 float16 (2 字节), 其余参数 float32
    lin_bytes = nlin * bits / 8 + nscale * 2
    tot_bytes = lin_bytes + nother * 4
    print(f"== {name}: 损失 {l:.4f} 困惑度 {p:.3f} 缩放系数个数 {nscale} 相对误差 {math.sqrt(err/Wsq):.4f} "
          f"线性层权重推算 {lin_bytes/1e6:.1f} MB 全模型推算 {tot_bytes/1e6:.1f} MB 前向一段用时 {timeit(m):.3f} s")
    print("   生成:", repr(gen(m)))
    if fn is not None: del m

# 离群值: 看几个层的 max|w| 和 99.9 分位
for n, mod in lin[:4]:
    a = mod.weight.abs().flatten()
    print(n, "max|w|", round(a.max().item(), 3), "99.9 分位", round(a.quantile(0.999).item(), 3) if a.numel() < 16_000_000 else None,
          "中位数", round(a.median().item(), 4))
