# 对应文章:第五节 5.3 小节,采样版验证规则的 100 万次模拟。
# 来源:文章 5.3 小节的代码块,原样。
# 运行:在 ai-basics/1.8-inference 下 python sim_sampling.py
# 输入:numpy;几秒。
# 采样版投机解码的验证规则:用 100 万次模拟核对最终分布等于大模型的 p
import numpy as np

rng = np.random.default_rng(0)
tok = ["A", "B", "C"]
p = np.array([0.5, 0.3, 0.2])   # 大模型的分布(手设)
q = np.array([0.2, 0.6, 0.2])   # 草稿模型的分布(手设)

acc = np.minimum(1, p / q)                 # 每个 token 被接受的概率
res = np.maximum(0, p - q); res = res / res.sum()   # 拒绝后重采样用的分布
print("接受概率 min(1,p/q):", acc.round(4).tolist())
print("总接受率 sum(min(p,q)):", np.minimum(p, q).sum().round(4))
print("重采样分布 norm(max(0,p-q)):", res.round(4).tolist())
print("理论最终分布 q*acc + (1-总接受率)*res:", (q * acc + (1 - np.minimum(p, q).sum()) * res).round(4).tolist())

N = 1_000_000
x = rng.choice(3, size=N, p=q)             # 草稿模型先猜
u = rng.random(N)
keep = u < acc[x]                          # 按 min(1,p/q) 决定留不留
y = np.where(keep, x, rng.choice(3, size=N, p=res))  # 不留就从重采样分布再抽
print(f"模拟 {N} 次,接受比例 {keep.mean():.4f}")
print("模拟最终分布:", {t: round(float((y == i).mean()), 4) for i, t in enumerate(tok)})
print("直接用草稿分布(不验证):", {t: round(float((x == i).mean()), 4) for i, t in enumerate(tok)})
