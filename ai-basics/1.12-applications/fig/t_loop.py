# 对应文章:2.2 小节(图 t_loop:一次工具调用里,模型写、程序做)。
# 来源:写文章时的原始脚本。
# 运行:在 fig 目录下 python t_loop.py,生成 t_loop.png。
# 输入:无(图里的文字取自 ../tools_min.out 问题 1 的真实输出)。
from base import *
from chk import chk

fig, ax = plt.subplots(figsize=(10, 4.6))
ax.set_xlim(0, 10); ax.set_ylim(0, 4.6); ax.axis('off')
ax.text(2.0, 4.3, '模型(只会写字)', ha='center', fontsize=13, color=BLUE, weight='bold')
ax.text(8.0, 4.3, '程序(真的去做)', ha='center', fontsize=13, color=ORG, weight='bold')
box(ax, 0.3, 3.0, 3.4, 0.9, '① 读到问题:37×489 等于多少?', BLUE, fs=11)
box(ax, 0.3, 1.6, 3.4, 0.9, '② 写出便条:\n<tool_call> calculator "37*489"', BLUE, fs=10.5)
box(ax, 6.3, 1.6, 3.4, 0.9, '③ 认出便条,调用 Python 函数\ncalculator("37*489")', ORG, fs=10.5)
box(ax, 6.3, 0.2, 3.4, 0.9, '④ 得到 18093,作为 tool 消息\n抄回对话', ORG, fs=10.5)
box(ax, 0.3, 0.2, 3.4, 0.9, '⑤ 读到 18093,写最终回答:\n37乘以489等于18093。', BLUE, fs=10.5)
arr(ax, 2.0, 3.0, 2.0, 2.5, BLUE)
arr(ax, 3.7, 2.05, 6.3, 2.05, GRAY)
arr(ax, 8.0, 1.6, 8.0, 1.1, ORG)
arr(ax, 6.3, 0.65, 3.7, 0.65, GRAY)
ax.text(5.0, 2.25, '只是一段文字', ha='center', fontsize=10.5, color='#374151')
ax.text(5.0, 0.85, '也只是一段文字', ha='center', fontsize=10.5, color='#374151')
chk(fig)
fig.savefig('t_loop.png')
