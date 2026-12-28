# 对应文章:2.2、2.3 小节(手算一步梯度;两类输入的分工;4 个专家的坍缩和负载均衡损失)。
# 来源:写文章时的原始脚本,只加了文件头注释。
# 运行:在本目录下 python m2_specialize.py,同时写出 m2_specialize.json 给 fig/m2_specialize_fig.py
# 输入:无,numpy。几秒。
# 2.2 / 2.3 的小模拟:专家怎么学会分工,为什么会坍缩
import numpy as np
import json

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

# ---------- 第一部分:手算一步(1 个 token,2 个专家) ----------
print("== 手算一步 ==")
sA, sB = 0.0, 0.0      # 路由器给 A、B 的分数(手设)
a, b = 0.8, -0.4       # 专家 A、B 的输出(手设,标量)
t = 1.0                # 目标值(手设)
lr = 0.5
w = softmax(np.array([sA, sB]))
y = w[0] * a + w[1] * b
L = 0.5 * (y - t) ** 2
print(f"权重 wA={w[0]:.3f} wB={w[1]:.3f}")
print(f"输出 y={y:.3f} 损失 L={L:.3f}")
gy = y - t
ga, gb = w[0] * gy, w[1] * gy            # 传给专家
gwA, gwB = gy * a, gy * b                # 传给权重
m = w[0] * gwA + w[1] * gwB
gsA, gsB = w[0] * (gwA - m), w[1] * (gwB - m)  # 传给路由分数
print(f"dL/dy={gy:.3f}")
print(f"dL/dwA={gwA:.3f} dL/dwB={gwB:.3f}")
print(f"dL/dsA={gsA:.3f} dL/dsB={gsB:.3f}")
print(f"dL/da={ga:.3f} dL/db={gb:.3f}")
sA, sB = sA - lr * gsA, sB - lr * gsB
a, b = a - lr * ga, b - lr * gb
print(f"更新后 sA={sA:.3f} sB={sB:.3f} a={a:.3f} b={b:.3f}")
for step in range(2, 6):
    w = softmax(np.array([sA, sB]))
    y = w[0] * a + w[1] * b
    gy = y - t
    gwA, gwB = gy * a, gy * b
    m = w[0] * gwA + w[1] * gwB
    gsA, gsB = w[0] * (gwA - m), w[1] * (gwB - m)
    ga, gb = w[0] * gy, w[1] * gy
    print(f"第{step}步前 wA={w[0]:.3f} y={y:.3f} L={0.5*gy*gy:.4f}")
    sA, sB = sA - lr * gsA, sB - lr * gsB
    a, b = a - lr * ga, b - lr * gb

# ---------- 第二部分:两类输入,2 个专家,学会分工 ----------
# 正数类 x in (0,1]:目标 2x;负数类 x in [-1,0):目标 -3x
# 专家 e 是一条直线 y = p_e*x + q_e;路由器分数 s_e = u_e*x + c_e
def target(x):
    return np.where(x > 0, 2 * x, -3 * x)

def run_two(seed=0, steps=400, lr=0.2, n=64):
    rng = np.random.default_rng(seed)
    P = rng.normal(0, 0.1, 2); Q = rng.normal(0, 0.1, 2)
    U = rng.normal(0, 0.1, 2); C = rng.normal(0, 0.1, 2)
    xt = np.linspace(-1, 1, 201); xt = xt[xt != 0]
    log = []
    for s in range(steps + 1):
        if s % 50 == 0:
            g = softmax(np.outer(xt, U) + C)
            pick = g.argmax(1)
            pos, neg = xt > 0, xt < 0
            yt = (g * (np.outer(xt, P) + Q)).sum(1)
            mse = np.mean((yt - target(xt)) ** 2)
            log.append((s, (pick[pos] == 0).mean(),
                        (pick[neg] == 0).mean(), mse))
        if s == steps:
            break
        x = rng.uniform(-1, 1, n)
        tt = target(x)
        h = np.outer(x, P) + Q          # (n,2) 专家输出
        g = softmax(np.outer(x, U) + C)  # (n,2) 路由权重
        y = (g * h).sum(1)
        gy = (y - tt) / n
        gh = g * gy[:, None]
        gg = h * gy[:, None]
        gs = g * (gg - (g * gg).sum(1, keepdims=True))
        P -= lr * (gh * x[:, None]).sum(0); Q -= lr * gh.sum(0)
        U -= lr * (gs * x[:, None]).sum(0); C -= lr * gs.sum(0)
    return log, (P, Q)

print("== 两类输入,2 个专家 ==")
print("步数 正数去A 负数去A 均方误差")
log2, (P, Q) = run_two()
for s, fp, fn, mse in log2:
    print(f"{s:4d} {fp:6.0%} {fn:7.0%} {mse:9.3f}")
print(f"专家A: y={P[0]:.2f}x+{Q[0]:.2f}")
print(f"专家B: y={P[1]:.2f}x+{Q[1]:.2f}")

# ---------- 第三部分:4 个专家,同一类数据,top-1 ----------
# 输入 x 是 8 维向量,都来自同一个分布;目标 tanh(x·w*)
# 专家 i 是线性的 W_i·x;每个 token 只送分数最高的 1 个专家
# 输出 = p_i * 专家i(x),p_i 是路由器给它的概率
def run_four(alpha, seed=1, steps=600, lr=0.1, n=128, E=4, d=8):
    rng = np.random.default_rng(seed)
    wt = rng.normal(0, 1, d)
    W = rng.normal(0, 0.1, (E, d)); R = rng.normal(0, 0.3, (d, E))
    log = []
    for s in range(steps + 1):
        x = rng.normal(0, 1, (n, d)); x[:, 0] += 2
        g = softmax(x @ R)
        pick = g.argmax(1)
        f = np.bincount(pick, minlength=E) / n
        if s % 100 == 0:
            log.append((s, f.copy()))
        if s == steps:
            break
        tt = np.tanh(x @ wt)
        idx = np.arange(n)
        he = (W[pick] * x).sum(1)
        pe = g[idx, pick]
        y = pe * he
        gy = (y - tt) / n
        ghe, gpe = pe * gy, he * gy
        gg = np.zeros_like(g); gg[idx, pick] = gpe
        # 均衡损失 aux = alpha*E*sum f_i*P_i,f 当常数
        gg += alpha * E * f[None, :] / n
        gs = g * (gg - (g * gg).sum(1, keepdims=True))
        np.add.at(W, pick, -lr * ghe[:, None] * x)
        R -= lr * x.T @ gs
    return log

res = {"two": [list(r) for r in log2]}
for alpha in (0.0, 0.1):
    print(f"== 4 个专家,同一类数据,alpha={alpha} ==")
    print("步数  专家0 专家1 专家2 专家3")
    lg = run_four(alpha)
    for s, f in lg:
        print(f"{s:4d} " + " ".join(f"{v:5.0%}" for v in f))
    res[f"four_{alpha}"] = [(s, f.tolist()) for s, f in lg]

print("== 4 个种子,第 600 步最大份额 ==")
print("alpha  种子0 种子1 种子2 种子3")
for alpha in (0.0, 0.01, 0.1):
    mx = [max(run_four(alpha, seed=k)[-1][1]) for k in range(4)]
    print(f"{alpha:5.2f} " + " ".join(f"{v:5.0%}" for v in mx))

# 第四部分:均衡损失手算(E=4,每 token 1 个专家)
print("== 均衡损失手算 ==")
for name, f, p in [("偏", [0.75, 0.25, 0, 0], [0.5, 0.3, 0.1, 0.1]),
                   ("匀", [0.25] * 4, [0.25] * 4)]:
    sfp = float(np.dot(f, p))
    print(f"{name}: sum f*P={sfp:.4f} E*sum={4*sfp:.2f}")

json.dump(res, open("m2_specialize.json", "w"))
