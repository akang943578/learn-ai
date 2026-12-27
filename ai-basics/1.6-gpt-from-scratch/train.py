"""在 tinyshakespeare 上训练字符级 GPT。命令行:python train.py [步数] [输出目录]"""
import sys, time, json, math, os, torch
from data_clean import *
from gpt_clean import GPT

steps = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
out = sys.argv[2] if len(sys.argv) > 2 else "out"
os.makedirs(out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
B, T = 64, 256
lr_max, lr_min, warm = 1e-3, 1e-4, 100
eval_every, eval_iters = 250, 50
snap_steps = {0, 100, 500, 1000, 2000, steps}       # 在这些步数存一段采样文字

torch.manual_seed(1337)
model = GPT(len(chars)).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.99), weight_decay=0.1)
scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
print("设备", dev, "参数", sum(p.numel() for p in model.parameters()), flush=True)

def lr_at(s):                                         # 预热 + 余弦衰减
    if s < warm: return lr_max * (s + 1) / warm
    r = (s - warm) / max(1, steps - warm)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * r))

@torch.no_grad()
def estimate():
    model.eval(); r = {}
    g = torch.Generator().manual_seed(123)            # 固定抽样,前后可比
    for split in ("train", "val"):
        ls = []
        for _ in range(eval_iters):
            x, y = get_batch(split, B, T, dev, g)
            with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
                ls.append(model(x, y)[1].item())
        r[split] = sum(ls) / len(ls)
    model.train(); return r

def sample(n=300, seed=0):
    model.eval(); g = torch.Generator(device=dev).manual_seed(seed)   # 生成器要和模型在同一个设备上
    ctx = torch.tensor([[stoi["\n"]]], device=dev)
    with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
        s = decode(model.generate(ctx, n, gen=g)[0].tolist())
    model.train(); return s

log, snaps, t0 = [], {}, time.time()
best = float("inf")                                   # 目前见过的最低验证损失
for s in range(steps + 1):
    if s % eval_every == 0 or s == steps:
        e = estimate(); e.update(step=s, time=round(time.time() - t0, 1)); log.append(e)
        print(f"步 {s:5d}  训练损失 {e['train']:.4f}  验证损失 {e['val']:.4f}  用时 {e['time']}s", flush=True)
        if e["val"] < best:                               # 验证损失创新低,就存一份(早停)
            best = e["val"]; torch.save(model.state_dict(), f"{out}/best.pt"); e["saved"] = True
    if s in snap_steps: snaps[s] = sample()
    if s == steps: break
    for gp in opt.param_groups: gp["lr"] = lr_at(s)
    x, y = get_batch("train", B, T, dev)
    with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
        loss = model(x, y)[1]
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update()

torch.save(model.state_dict(), f"{out}/model.pt")
json.dump(dict(log=log, snaps={str(k): v for k, v in snaps.items()}, steps=steps), open(f"{out}/train_log.json", "w"), ensure_ascii=False)
print("已保存", out, flush=True)
