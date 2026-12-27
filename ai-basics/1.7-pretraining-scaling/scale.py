"""1.7 规模曲线实验。训练循环照 1.6 的 train.py:AdamW、预热 + 余弦衰减、梯度裁剪、float16 混合精度。
命令行:python scale.py
每跑完一个配置,就把结果追加进 scale_results.json。"""
import time, json, math, os, torch
from data_clean import *
from gpt_clean import GPT

dev = "cuda" if torch.cuda.is_available() else "cpu"
B, T = 64, 256
lr_max, lr_min, warm = 1e-3, 1e-4, 100          # 和 1.6 完全一样,所有大小统一用
p_drop = 0.2                                    # 和 1.6 一样
SIZES = {"d32": (32, 1, 2), "d64": (64, 2, 4), "d96": (96, 3, 4), "d128": (128, 4, 4),
         "d192": (192, 4, 6), "d256": (256, 6, 8), "d384": (384, 6, 6)}
# 实验 1:7 个大小都跑 2000 步。实验 2:挑几个大小换步数(2000 步复用实验 1)。
# 为了把总时长压在约 40 分钟,只有最小的 d96 加跑 4000 步。
RUNS = [("N", k, 2000) for k in SIZES] + \
       [("C", "d96", s) for s in (250, 500, 1000, 4000)] + \
       [("C", k, s) for k in ("d192", "d256") for s in (250, 500, 1000)] + \
       [("C", "d384", s) for s in (500, 1000)]
OUT = "scale_results.json"


@torch.no_grad()
def val_full(model):
    """整个验证集按 256 一段、不重叠地切开,一段不落地算平均损失(和 1.6 的 exp.py 一样)。"""
    model.eval()
    starts = list(range(0, len(val) - T - 1, T))
    ls = []
    for j in range(0, len(starts), 64):
        ix = starts[j:j + 64]
        x = torch.stack([val[i:i + T] for i in ix]).to(dev)
        y = torch.stack([val[i + 1:i + T + 1] for i in ix]).to(dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
            logits = model(x)[0]
        l = torch.nn.functional.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none")
        ls += l.view(len(ix), T).mean(1).tolist()
    model.train()
    return sum(ls) / len(ls), len(ls)


@torch.no_grad()
def estimate(model, split, n=20):
    model.eval(); g = torch.Generator().manual_seed(123); ls = []
    for _ in range(n):
        x, y = get_batch(split, B, T, dev, g)
        with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
            ls.append(model(x, y)[1].item())
    model.train(); return sum(ls) / len(ls)


def run(exp, name, steps):
    d, L, H = SIZES[name]
    torch.manual_seed(1337)
    model = GPT(len(chars), T, d, L, H, p_drop).to(dev)
    n_all = sum(p.numel() for p in model.parameters())
    n_emb = model.wte.weight.numel() + model.wpe.weight.numel()
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.99), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))

    def lr_at(s):                                # 每次按自己的步数重新算余弦
        if s < warm: return lr_max * (s + 1) / warm
        r = (s - warm) / max(1, steps - warm)
        return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * r))

    curve, train_time = [], 0.0
    t0 = time.time()
    for s in range(steps):
        if s > 0 and s % 500 == 0:               # 中途抽 20 批看验证损失,用来看有没有过拟合
            curve.append(dict(step=s, val=round(estimate(model, "val"), 4)))
        if dev == "cuda": torch.cuda.synchronize()
        ts = time.time()
        for gp in opt.param_groups: gp["lr"] = lr_at(s)
        x, y = get_batch("train", B, T, dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=(dev == "cuda")):
            loss = model(x, y)[1]
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        if dev == "cuda": torch.cuda.synchronize()
        train_time += time.time() - ts
    wall = time.time() - t0
    vf, nch = val_full(model)
    tr = estimate(model, "train")
    tokens = steps * B * T
    r = dict(exp=exp, name=name, d=d, n_layer=L, n_head=H, steps=steps, B=B, T=T, lr_max=lr_max, dropout=p_drop,
             params=n_all, params_nonemb=n_all - n_emb, tokens=tokens,
             C_6N=6 * n_all * tokens, C_6N_nonemb=6 * (n_all - n_emb) * tokens,
             val_full=round(vf, 4), val_chunks=nch, train_est20=round(tr, 4), curve=curve,
             sec_per_step=round(train_time / steps, 4), train_sec=round(train_time, 1), wall_sec=round(wall, 1))
    print(f"{exp} {name} 参数 {n_all} 步 {steps} 验证(全) {vf:.4f} 训练(20批) {tr:.4f} "
          f"每步 {r['sec_per_step']}s 用时 {r['wall_sec']}s", flush=True)
    return r


if __name__ == "__main__":
    print("设备", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", flush=True)
    res = json.load(open(OUT)) if os.path.exists(OUT) else []
    done = {(r["exp"], r["name"], r["steps"]) for r in res}
    T_start = time.time()
    for exp, name, steps in RUNS:
        if (exp, name, steps) in done: continue
        res.append(run(exp, name, steps))
        json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
        print(f"累计 {round(time.time() - T_start)}s", flush=True)
    print("全部完成", flush=True)
