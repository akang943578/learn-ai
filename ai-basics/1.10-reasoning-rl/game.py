# 对应文章:第三节 3.1~3.5 小节,猜答案小游戏和各张手算表。
# 运行:在 ai-basics/1.10-reasoning-rl 下 python game.py;会写出 game_curves.npy(画 w3_game 图用)。
# 3.1~3.5 的手算数字。规则全部手设,只用 numpy
import numpy as np

def step(p, k, delta):
    """抽到 k,给 k 加 delta,其余两个平分 -delta,再裁到 [0,1] 并归一"""
    p = p.copy()
    p[k] += delta
    for j in range(len(p)):
        if j != k:
            p[j] -= delta / (len(p) - 1)
    p = np.clip(p, 0, 1)
    return p / p.sum()

names = "ABC"
print("3.1 手算: B 对, 对了 +0.1 错了 -0.1")
p = np.ones(3) / 3
print("start", np.round(p, 3))
for k in [0, 1, 2]:                     # 手设抽到 A, B, C
    r = 1 if k == 1 else 0
    p = step(p, k, 0.1 if r else -0.1)
    print("draw", names[k], "r", r, np.round(p, 3))

print("3.1 模拟: 同一规则, 30 轮, 种子 0~19")
curves = []
for s in range(20):
    rng = np.random.default_rng(s)
    p = np.ones(3) / 3
    c = [p[1]]
    for t in range(30):
        k = rng.choice(3, p=p)
        p = step(p, k, 0.1 if k == 1 else -0.1)
        c.append(p[1])
    curves.append(c)
curves = np.array(curves)
for t in [0, 5, 10, 20, 30]:
    print(f"round {t:2d} pB mean {curves[:, t].mean():.3f}"
          f" min {curves[:, t].min():.3f}")
np.save("game_curves.npy", curves)

print("3.2 奖励全正: 对 2 错 1, 调整 = 0.1 x 奖励")
p = np.ones(3) / 3
p2 = step(p, 0, 0.1 * 1)                 # 抽到错的 A
print("draw A r 1 ->", np.round(p2, 3))
draws, rs = [0, 1, 2, 1], np.array([1, 2, 1, 2])
b = rs.mean()
print("group", [names[k] for k in draws], "r", rs, "mean", b,
      "adv", rs - b)

print("3.3 token 例子 (概率手设)")
before = np.array([0.30, 0.60, 0.40])
after = np.array([0.33, 0.63, 0.45])
print("before", before, "prod", round(before.prod(), 4))
print("after ", after, "prod", round(after.prod(), 4))

print("3.5 GRPO G=4")
for r in [[1, 0, 0, 1], [1, 1, 1, 1], [0, 0, 0, 1]]:
    r = np.array(r, float)
    m, s = r.mean(), r.std()
    a = np.zeros(4) if s == 0 else (r - m) / s
    print(r, m, round(s, 3), np.round(a, 3))
for q in [0.02, 0.1, 0.5, 0.9, 0.98]:
    print("p", q, "signal", round(1 - q**4 - (1 - q)**4, 4))
print("clip ratio 1.5 eps 0.2 ->", min(1.5, 1 + 0.2))

print("3.2 只看抽到错的 A 这一次, 调整 = 0.1 x 权重")
p = np.ones(3) / 3
print("不减基线 权重 +1", np.round(step(p, 0, 0.1 * 1), 3))
print("减基线 权重 -0.5", np.round(step(p, 0, 0.1 * -0.5), 3))

print("3.5 除不除标准差")
for r in [[1, 0, 0, 1], [1, 1, 1, 0]]:
    r = np.array(r, float)
    print(r, "减平均", np.round(r - r.mean(), 3),
          "再除std", np.round((r - r.mean()) / r.std(), 3))
