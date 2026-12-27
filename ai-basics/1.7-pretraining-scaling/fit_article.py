# 对应文章:第三节 3.3、3.4 小节的拟合代码块。
# 来源:文章 3.3 小节的代码块;输入路径从 scale_results.json 改成 results/scale_results.json,其余原样。
# 运行:在 ai-basics/1.7-pretraining-scaling 下 python fit_article.py
# 输入:results/scale_results.json。
import json, numpy as np
R = json.load(open("results/scale_results.json"))          # Colab 上 scale.py 写出的 19 条结果
exp1 = [r for r in R if r["exp"] == "N"]            # 实验 1:7 个大小,各 2000 步
N = np.array([r["params_nonemb"] for r in exp1], float)
L = np.array([r["val_full"] for r in exp1])
k, b = np.polyfit(np.log10(N[1:5]), np.log10(L[1:5]), 1)   # 只拿 d64~d192 五个点
print(f"d64~d192:log L = {b:.4f} + ({k:.4f}) × log N")
print(f"N 翻倍,损失乘 2^({k:.4f}) = {pow(2, k):.4f}")
k7 = np.polyfit(np.log10(N), np.log10(L), 1)[0]
print(f"7 个点一起拟合的斜率 {k7:.4f}")
pts = sorted((r["C_6N"], r["val_full"], r["name"], r["steps"]) for r in R)
env, best = [], 99
for p in pts:                                       # 按 C 从小到大,只留比前面所有点都低的
    if p[1] < best:
        env.append(p); best = p[1]
e = [p for p in env if p[0] > 3.5e13]
kc = np.polyfit(np.log10([p[0] for p in e]), np.log10([p[1] for p in e]), 1)[0]
print("下包络线上 C > 3.5e13 的点:", [f"{p[2]}×{p[3]}" for p in e])
print(f"拟合斜率 {kc:.4f}")
