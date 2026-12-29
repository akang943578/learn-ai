# 对应文章:2.3 第二节 2.4~2.5(手写对比损失,训练玩具 CLIP)
# 来源:写文章时的原始脚本,只用 torch CPU,几秒跑完。
# 运行:python toy.py [N] [噪声] [温度,0=可学习从 0.07 起] [末次迭代编号]
# 输入:无(数据随机生成);输出:打印损失和准确率,存 toy_mat_N*_noise*.pt。
import sys, torch, torch.nn.functional as F
N = int(sys.argv[1]) if len(sys.argv) > 1 else 32       # batch 大小
NOISE = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
FIX_T = float(sys.argv[3]) if len(sys.argv) > 3 else 0
STEPS = int(sys.argv[4]) if len(sys.argv) > 4 else 500
D, DI, DT, E = 16, 32, 24, 16     # 隐藏意思、图特征、文特征、公共空间
g = torch.Generator().manual_seed(0)
A, B = torch.randn(DI, D, generator=g), torch.randn(DT, D, generator=g)
def pairs(n):                     # n 个意思,各写成一张「图」和一句「话」
    z = torch.randn(n, D, generator=g)
    return (z @ A.T + NOISE * torch.randn(n, DI, generator=g),
            z @ B.T + NOISE * torch.randn(n, DT, generator=g))
def sim(Wi, Wt, x, t):            # 余弦相似度矩阵 N×N
    return F.normalize(x @ Wi, dim=1) @ F.normalize(t @ Wt, dim=1).T
def clip_loss(s, scale):          # s: 余弦矩阵;scale = 1/温度
    y = torch.arange(len(s))      # 正确答案在对角线
    l = scale * s
    return (F.cross_entropy(l, y) + F.cross_entropy(l.T, y)) / 2
Xte, Tte = pairs(1000)            # 固定测试集,训练时不用
def acc(Wi, Wt, n):               # 每 n 对一组,图在 n 句话里挑对的比例
    s = [(sim(Wi, Wt, Xte[i:i+n], Tte[i:i+n]).argmax(1)
          == torch.arange(n)).float().mean() for i in range(0, 1000, n)]
    return torch.stack(s).mean().item()
torch.manual_seed(1)
Wi = (torch.randn(DI, E) / DI**0.5).requires_grad_()
Wt = (torch.randn(DT, E) / DT**0.5).requires_grad_()
logs = torch.tensor(1 / (FIX_T or 0.07)).log().requires_grad_()
opt = torch.optim.Adam([Wi, Wt] + ([] if FIX_T else [logs]), lr=1e-2)
before = sim(Wi, Wt, Xte[:8], Tte[:8]).detach()
for step in range(STEPS + 1):
    # 编号从 0 起：损失在更新前算；同一行的准确率和温度在更新后测。
    x, t = pairs(N)
    loss = clip_loss(sim(Wi, Wt, x, t), logs.exp().clamp(max=100))
    opt.zero_grad(); loss.backward(); opt.step()
    if step % (STEPS // 5) == 0:
        print(f"step {step:3d} loss {loss.item():.3f} "
              f"acc@8 {acc(Wi, Wt, 8):.3f} acc@100 {acc(Wi, Wt, 100):.3f}"
              f" T {1 / logs.exp().item():.3f}")
after = sim(Wi, Wt, Xte[:8], Tte[:8]).detach()
torch.save({'before': before, 'after': after}, f'toy_mat_N{N}_noise{NOISE:g}.pt')
