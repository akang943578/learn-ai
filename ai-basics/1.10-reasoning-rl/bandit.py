# 对应文章:第二节 2.6 小节「5 选 1 小模拟」,基线对比。
# 来源:写文章时的原始脚本,原样。
# 运行:在 ai-basics/1.10-reasoning-rl 下 python bandit.py
# 输入:无,只用 torch,几秒;会写出 bandit_curves.pt(画图用)。
import torch, statistics as st
K, STEPS, B, LR, SEEDS = 5, 200, 4, 0.5, 20
def run(seed, use_base, off=0.0):
    g=torch.Generator().manual_seed(seed)
    th=torch.zeros(K); curve=[]; ema=0.0
    for t in range(STEPS):
        p=torch.softmax(th,0); curve.append(p[0].item())
        a=torch.multinomial(p,B,replacement=True,generator=g)
        r=(a==0).float()+off
        b=ema if use_base else 0.0
        adv=r-b
        ema=0.9*ema+0.1*r.mean().item()
        grad=torch.zeros(K)
        for ai,vi in zip(a,adv):
            oh=torch.zeros(K); oh[ai]=1
            grad+=vi*(oh-p)            # (r-b) * grad log pi(a)
        th=th+LR*grad/B
    curve.append(torch.softmax(th,0)[0].item())
    return curve
def first(c,x=0.9):
    for i,v in enumerate(c):
        if v>=x: return i
    return None
out={}
for off in (0.0,1.0):
  for name,ub in (("no_baseline",False),("baseline",True)):
    cs=[run(s,ub,off) for s in range(SEEDS)]
    out[(off,name)]=cs
    fs=[first(c) for c in cs]
    ok=[f for f in fs if f is not None]
    mean=st.mean(ok) if ok else float('nan'); sd=st.pstdev(ok) if ok else float('nan')
    print(f"offset={off} {name}: reach0.9 {len(ok)}/{SEEDS}, steps mean {mean:.1f} std {sd:.1f}, final p mean {st.mean(c[-1] for c in cs):.3f} min {min(c[-1] for c in cs):.3f}, p@50 mean {st.mean(c[50] for c in cs):.3f}")
# single-sample gradient variance at init (p=0.2 each), 100000 samples
g=torch.Generator().manual_seed(123); N=100000
p=torch.full((K,),0.2)
a=torch.multinomial(p,N,replacement=True,generator=g)
oh=torch.nn.functional.one_hot(a,K).float()
for off in (0.0,1.0):
  r=(a==0).float()+off
  for name,b in (("no_baseline",0.0),("baseline=mean reward",0.2+off)):
    G=(r-b).unsqueeze(1)*(oh-p)
    print(f"grad@init offset={off} {name}: mean(logit0) {G[:,0].mean():.4f} total var {G.var(0).sum():.4f}")
torch.save(out,"bandit_curves.pt")
