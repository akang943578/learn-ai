# 对应文章:第二节 2.4 小节「用 FlopCounterMode 实测」。
# 来源:原始脚本 flops_count.py;删掉了指向写作机器目录的 sys.path 那行,json 改写到当前目录,其余原样。
# 运行:在 ai-basics/1.7-pretraining-scaling 下 PYTHONPATH=../1.6-gpt-from-scratch python flops_count.py
# 输入:无;生成 flops_count.json(不提交)。CPU 上约 10 秒。
import torch, json
from gpt_clean import GPT
from torch.utils.flop_counter import FlopCounterMode

torch.manual_seed(0)
torch.set_num_threads(2)
V, T, B = 65, 256, 1
m = GPT(V)
N = sum(p.numel() for p in m.parameters())
print("参数 N =", f"{N:,}")
x = torch.randint(0, V, (B, T))
y = torch.randint(0, V, (B, T))

fwd = FlopCounterMode(display=False)
with fwd:
    loss = m(x, y)[1]
bwd = FlopCounterMode(display=False)
with bwd:
    loss.backward()

def by_op(c):
    out = {}
    for op, n in c.get_flop_counts()["Global"].items():
        out[str(op).split(".")[1]] = n
    return out

F, Bk = fwd.get_total_flops(), bwd.get_total_flops()
tok = B * T
print(f"一段 {B}×{T} = {tok} 个字符")
print("前向 FLOPs:", f"{F:,}", " 按算子:", by_op(fwd))
print("反向 FLOPs:", f"{Bk:,}", " 按算子:", by_op(bwd))
print("反向 ÷ 前向:", round(Bk / F, 4))
print("每个字符 前向:", f"{F / tok:,.0f}", " 反向:", f"{Bk / tok:,.0f}", " 合计:", f"{(F + Bk) / tok:,.0f}")
print("6N =", f"{6 * N:,}", " 实测 ÷ 6N =", round((F + Bk) / tok / (6 * N), 4))
json.dump(dict(N=N, B=B, T=T, fwd=F, bwd=Bk, fwd_ops=by_op(fwd), bwd_ops=by_op(bwd)),
          open("flops_count.json", "w"), indent=1)
