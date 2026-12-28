# 对应文章:第四节 4.3、4.5、4.6 小节 GRPO 式 RL、继续 SFT 对照。
# 来源:写文章时的原始脚本,原样。
# 运行:先 python arith_sft.py,再 python arith_rl.py(CPU 约 15 分钟),写出 rl_result.json。
# 输入:sft.pt。
import sys, time, json, copy, random, torch
from arith_data import *
torch.set_num_threads(2)
B, G, STEPS, EVERY = 32, 8, 150, 10
test, sft_pool, rest = make_split()
demo = test[:6]

def load():
    m = new_model(); m.load_state_dict(torch.load("sft.pt")); m.train(); return m

def sample_demo(m, seed):
    g = torch.Generator().manual_seed(seed)
    out = m.generate(prompt_ids(demo), R, 1.0, gen=g)[:, P:]
    return [dec(o.tolist()).split("\n")[0] for o in out]

def run(mode, beta=0.0, lr=1e-4, seed=0):
    torch.manual_seed(seed); rng = random.Random(seed)
    m = load(); ref = copy.deepcopy(m).eval()
    opt = torch.optim.AdamW(m.parameters(), lr)
    log, t0 = [], time.time(); tt = 0.0
    acc, cy, nc = evaluate(m, test)
    log.append(dict(step=0, acc=acc, cy=cy, nc=nc, t=0.0))
    for step in range(1, STEPS + 1):
        ps = rest[(step-1)*B: step*B]            # 每步 32 道没用过的新题
        if mode == "sft":
            sft_step(m, opt, ps)
            rec = {}
        else:
            # ---- 核心:采样 G 个、算奖励、组内标准化、损失 ----
            rep = [p for p in ps for _ in range(G)]
            with torch.no_grad():
                seq = m.generate(prompt_ids(rep), R, 1.0)
            ans = seq[:, P:]
            r = torch.tensor([float(is_correct(ans[i], a, b))
                              for i, (a, b) in enumerate(rep)]).view(B, G)
            A = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-6)
            nl = (ans == NL).int().cumsum(1)     # 第一个换行(含)之前才算
            mask = ((nl == 0) | ((nl == 1) & (ans == NL))).float()
            logits, _ = m(seq[:, :-1])
            lp = torch.log_softmax(logits, -1).gather(2, seq[:, 1:, None])[..., 0][:, P-1:]
            loss = -(A.view(-1, 1) * lp * mask).sum() / mask.sum()
            if beta > 0:
                with torch.no_grad():
                    rl = ref(seq[:, :-1])[0]
                    rlp = torch.log_softmax(rl, -1).gather(2, seq[:, 1:, None])[..., 0][:, P-1:]
                d = rlp - lp                       # k3 估计: e^d - d - 1
                loss = loss + beta * ((d.exp() - d - 1) * mask).sum() / mask.sum()
            opt.zero_grad(); loss.backward(); opt.step()
            rec = dict(reward=r.mean().item(),
                       all1=(r.min(1).values == 1).float().mean().item(),
                       all0=(r.max(1).values == 0).float().mean().item())
        if step % EVERY == 0:
            tt = time.time() - t0
            acc, cy, nc = evaluate(m, test)
            log.append(dict(step=step, acc=acc, cy=cy, nc=nc, t=tt, **rec))
            print(f"{mode} b={beta} s{step:3d} acc {acc:.3f} rw {rec.get('reward',0):.2f}"
                  f" {tt:.0f}s", flush=True)
        elif rec:
            log.append(dict(step=step, **rec))
    return dict(log=log, demo=sample_demo(m, 123), time=time.time() - t0)

if __name__ == "__main__":
    res = {"demo_q": [f"{a}+{b}" for a, b in demo], "demo_sft": sample_demo(load(), 123)}
    for name, mode, beta in [("rl", "rl", 0.0), ("rl_kl", "rl", 0.05), ("sft", "sft", 0.0)]:
        res[name] = run(mode, beta)
        json.dump(res, open("rl_result.json", "w"))
