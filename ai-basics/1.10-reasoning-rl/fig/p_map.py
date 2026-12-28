# 对应文章:开头「全篇路线图」的图 p_map。
# 运行:cd fig; python p_map.py
"""全篇路线图 p_map:训练一个推理模型的一圈流程,每个框旁注在第几节讲。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk

steps = [
    ("基座模型", "只做过预训练、会接着往下写的大模型", "第二节讲", GRAY),
    ("出题 + 程序判分", "数学题、代码题:答案对不对,程序能判", "第三节讲", BLUE),
    ("写思考和答案", "模型先写一段思考,再写最终答案", "第一节先看真实例子", BLUE),
    ("打分", "答案对得 1 分,错得 0 分", "第三节讲", BLUE),
    ("同一道题的多份回答互相比", "比这组平均好的算「好」,差的算「差」", "第三节讲", BLUE),
    ("调概率", "「好」回答里的字,下次更容易写出来", "第三节讲", BLUE),
    ("重复几千步", "每一步换一批新题,再走一遍上面五步", "第二节讲,第四节动手", ORG),
    ("思考变长、准确率上升", "R1 上看到的现象:没人教它写长思考,它自己越写越长", "第二节讲;第四节小实验见结果(不一定变长)", GREEN),
]
n = len(steps)
H = 0.78; gap = 0.42
fig, ax = plt.subplots(figsize=(11.2, 9.6))
ax.set_xlim(0, 11.2); ax.set_ylim(-0.3, n * (H + gap) + 0.1); ax.axis('off')
ys = []
for i, (t, note, sec, c) in enumerate(steps):
    y = (n - 1 - i) * (H + gap) + 0.2
    ys.append(y)
    box(ax, 1.6, y, 3.6, H, t, c, fs=12.5)
    ax.text(5.5, y + H * 0.66, note, ha='left', va='center', fontsize=11, color='#374151')
    ax.text(5.5, y + H * 0.2, sec, ha='left', va='center', fontsize=11, color=c if c != GRAY else '#4b5563', weight='bold')
    if i:
        arr(ax, 3.4, ys[i - 1], 3.4, y + H)
# 循环箭头:从「重复几千步」回到「出题 + 程序判分」
yr, yq = ys[6], ys[1]
ax.annotate('', xy=(1.6, yq + H / 2), xytext=(1.6, yr + H / 2),
            arrowprops=dict(arrowstyle='-|>', color=ORG, lw=1.8, connectionstyle='bar,fraction=-0.12'))
ax.text(0.55, (yr + yq) / 2 + H / 2, "一圈\n就是\n一步\n训练", ha='center', va='center', fontsize=11, color=ORG)
chk(fig)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'p_map.png'))
