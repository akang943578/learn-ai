# 对应文章:第四节 4.1~4.3 小节,数的格式和手算量化。
# 来源:写文章时的原始脚本,原样。
# 运行:在 ai-basics/1.8-inference 下 python toy.py
# 输入:无;几秒。
import torch
torch.set_printoptions(precision=6)
print("torch", torch.__version__)
for dt in (torch.float32, torch.float16, torch.bfloat16):
    f = torch.finfo(dt)
    print(dt, "bits", f.bits, "max", f.max, "min_normal", f.tiny, "eps", f.eps)
for dt in (torch.int8,):
    i = torch.iinfo(dt)
    print(dt, "bits", i.bits, "min", i.min, "max", i.max)
print("int4 (PyTorch 无通用 int4 dtype): 有符号范围 -8..7, 对称量化用 -7..7")
# 同一个数在三种浮点里
x = torch.tensor([0.1, 1/3, 70000.0, 1e-8])
for dt in (torch.float32, torch.float16, torch.bfloat16):
    print(str(dt)[6:], *[f"{v:.10g}" for v in x.to(dt).float().tolist()])  # 去掉 torch. 前缀,一行短于 70 字符

def fq(w, bits):
    qmax = 2 ** (bits - 1) - 1
    s = w.abs().max() / qmax
    q = torch.round(w / s).clamp(-qmax, qmax)
    return s, q, q * s

w = torch.tensor([0.12, -0.50, 0.33, 0.05, -0.27])
for bits in (8, 4):
    s, q, d = fq(w, bits)
    print(f"--- int{bits} scale={s.item():.8f}")
    for a, b, c in zip(w.tolist(), q.tolist(), d.tolist()):
        print(f"w={a:+.2f} w/s={a/s.item():+.4f} q={int(b):+d} w'={c:+.6f} err={c-a:+.6f}")
    print("mean|err|", (d - w).abs().mean().item())

# 离群值: 8 个数, 其中一个 8.0
w2 = torch.tensor([0.12, -0.50, 0.33, 0.05, -0.27, 0.41, -0.08, 8.00])
print("=== outlier, int4")
s, q, d = fq(w2, 4)
print("per-tensor scale", s.item(), "q", q.tolist(), "deq", [round(v, 4) for v in d.tolist()])
print("per-tensor mean|err| first7", (d - w2)[:7].abs().mean().item())
# 组大小 4
dd = []
for g in range(2):
    sg, qg, dg = fq(w2[4*g:4*g+4], 4)
    print(f"group{g} scale", sg.item(), "q", qg.tolist(), "deq", [round(v, 4) for v in dg.tolist()])
    dd.append(dg)
dd = torch.cat(dd)
print("group mean|err| first7", (dd - w2)[:7].abs().mean().item(), "group0 mean|err|", (dd-w2)[:4].abs().mean().item())
