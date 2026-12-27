"""训练完成后在 Colab 上运行:生成样例、温度和 top-k、速度对比。结果写 exp.json。"""
import json, time, math, torch, torch.nn.functional as F
from data_clean import *
from gpt_clean import GPT
dev = "cuda"
import sys, os
ck = sys.argv[1] if len(sys.argv) > 1 else "out/best.pt"      # 用哪个检查点
tag = sys.argv[2] if len(sys.argv) > 2 else "exp"
m = GPT(len(chars)).to(dev); m.load_state_dict(torch.load(ck)); m.eval()
R = {}
ctx = torch.tensor([encode("ROMEO:\n")], device=dev)
def gen(n, t=1.0, k=None, seed=0, c=ctx):
    g = torch.Generator(device=dev).manual_seed(seed)
    return decode(m.generate(c, n, temperature=t, top_k=k, gen=g)[0].tolist())
R["long"] = gen(800)
R["temp"] = {str(t): gen(250, t=t) for t in [0.3, 0.8, 1.0, 1.5]}
R["topk"] = {str(k): gen(250, k=k) for k in [1, 5, 65]}
# 下一个字符的概率分布,上文 "ROMEO:\nI will "
c2 = torch.tensor([encode("ROMEO:\nI will ")], device=dev)
with torch.no_grad(): lg = m(c2)[0][0, -1]
for t in [0.5, 1.0, 2.0]:
    p = F.softmax(lg / t, -1); top = torch.topk(p, 8)
    R[f"dist_{t}"] = [(itos[i], round(float(v), 4)) for v, i in zip(top.values.tolist(), top.indices.tolist())]
# 验证集完整损失(不抽样,按 256 一段切开)
with torch.no_grad():
    ls = []; T = 256
    for i in range(0, len(val) - T - 1, T):
        x = val[i:i+T][None].to(dev); y = val[i+1:i+T+1][None].to(dev)
        ls.append(m(x, y)[1].item())
R["val_full"] = sum(ls) / len(ls); R["val_chunks"] = len(ls)
# 生成速度
torch.cuda.synchronize(); t0 = time.time(); gen(500, seed=1); torch.cuda.synchronize(); R["gen_500_gpu_s"] = time.time() - t0
R["ckpt"] = ck
json.dump(R, open(tag + ".json", "w"), ensure_ascii=False)
print(json.dumps(R, ensure_ascii=False)[:3000])
