# 对应文章:第三节 3.3 小节「两头为什么变平」的局部斜率表和 3.4、3.5 小节的数。
# 来源:原始脚本 fit.py;输入路径改成 results/scale_results.json,其余原样。
# 运行:在 ai-basics/1.7-pretraining-scaling 下 python fit.py
# 输入:results/scale_results.json。
"""1.7 规模定律:用 results/scale_results.json 重新拟合幂律(云服务器上运行)。"""
import json, numpy as np
R = json.load(open("results/scale_results.json"))
print("配置数", len(R))
N1 = [r for r in R if r["exp"] == "N"]
names = [r["name"] for r in N1]
Nn = np.array([r["params_nonemb"] for r in N1], float)
L = np.array([r["val_full"] for r in N1])
def fit(x, y):
    k, b = np.polyfit(np.log10(x), np.log10(y), 1); return k, 10 ** b
k, a = fit(Nn[1:5], L[1:5])
print(f"实验1 d64~d192 拟合: 斜率 {k:.4f}  L = {a:.3f} * N^({k:.4f})")
k7, a7 = fit(Nn, L); print(f"实验1 7 点全拟合: 斜率 {k7:.4f}")
for i in range(6):
    s = np.log(L[i+1]/L[i]) / np.log(Nn[i+1]/Nn[i])
    print(f"  局部斜率 {names[i]}->{names[i+1]}: {s:.3f}")
for i in range(7):
    print(f"  {names[i]} 拟合线预测 {a*Nn[i]**k:.4f} 实际 {L[i]:.4f}")
# 实验 2:全部 19 点,按 C 排序取下包络
pts = sorted([(r["C_6N"], r["val_full"], r["name"], r["steps"]) for r in R])
env, best = [], 9
for p in pts:
    if p[1] < best: env.append(p); best = p[1]
print("下包络线:")
for p in env: print(f"  C={p[0]:.3e} L={p[1]:.4f} {p[2]} {p[3]}步")
e = [p for p in env if p[0] >= 3.5e13]
kc, ac = fit([p[0] for p in e], [p[1] for p in e])
print(f"实验2 下包络 {len(e)} 点(C>=3.6e13) 拟合斜率 {kc:.4f}")
kca, _ = fit([p[0] for p in env], [p[1] for p in env]); print(f"下包络全部 {len(env)} 点 斜率 {kca:.4f}")
print("Kaplan 2^-0.076 =", round(2 ** -0.076, 4), " 我们 2^k =", round(2 ** k, 4))
# Chinchilla 粗算
print("100 万字符 / 20 =", 1003854 / 20)
print("1.6 模型配 20 token/参数需要 D =", 10770816 * 20)
print("实验1 每个 2000 步 D =", 2000*64*256, " 对应 20 倍参数 =", 2000*64*256/20)
