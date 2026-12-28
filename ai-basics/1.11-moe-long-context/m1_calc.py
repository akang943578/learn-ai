# 对应文章:1.1、1.3 小节(稠密模型每 token 运算;8 专家 top-2 的参数账,含半宽专家)。
# 来源:写文章时的原始脚本,只加了文件头注释。
# 运行:在本目录下 python m1_calc.py
# 输入:无。几秒。
# 稠密模型:前向每 token 约 2N 次运算(1.7 第二节)
for name, N in [("1 亿", 1e8), ("10 亿", 1e9), ("1000 亿", 1e11)]:
    per = 2 * N
    print(f"N={name:6s} 每token {per:.0e} 次  1000个token {per*1000:.0e} 次")

# GPT-2 小号尺寸的一层前馈,换成 8 专家 top-2
d, h, E, k = 768, 3072, 8, 2
ffn = d*h + h + h*d + d      # 一个专家(两个带偏置的线性层)
router = d*E                 # 路由器,不带偏置
tot = E*ffn + router
act = k*ffn + router
print("dense", ffn, "router", router)
print("moe total", tot, "active", act)
print(f"total/dense {tot/ffn:.3f} active/dense {act/ffn:.3f}")

# 真实模型:总参数和激活参数(单位 B,十亿,来自论文摘要)
for name, T, A in [("Mixtral 8x7B", 47, 13), ("DeepSeek-V3", 671, 37)]:
    print(f"{name:13s} 激活/总 {A/T*100:.1f}%  总/激活 {T/A:.1f} 倍")

# 想让每 token 运算和稠密一样:每个专家中间宽度减半
h2 = h // 2
ffn2 = d*h2 + h2 + h2*d + d
tot2, act2 = E*ffn2 + router, k*ffn2 + router
print("half expert", ffn2, "total", tot2, "active", act2)
print(f"total/dense {tot2/ffn:.3f} active/dense {act2/ffn:.3f}")
