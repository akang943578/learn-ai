# 画图的公共设置(中文字体、颜色、几个画框函数),被 make_figures.py import。
# 来源:写文章时的画图公共脚本 base.py,原样(里面有几个本篇没用到的函数,是几篇文章共用的)。
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, math
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, Arc
for f in fm.findSystemFonts():
    if 'NotoSansCJK-Regular' in f: fm.fontManager.addfont(f)
plt.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'],'axes.unicode_minus':False,'figure.dpi':150,'savefig.bbox':'tight'})
BLUE='#2563eb';RED='#dc2626';GREEN='#16a34a';GRAY='#9ca3af';ORG='#ea580c';PUR='#7c3aed'
def clean(ax):
    for s in ('top','right'): ax.spines[s].set_visible(False)
def vec(ax,v,c,label=None,o=(0,0),lw=2.4,off=(0.08,0.08),fs=11,ls='-'):
    ax.annotate('',xy=(o[0]+v[0],o[1]+v[1]),xytext=o,arrowprops=dict(arrowstyle='-|>',color=c,lw=lw,ls=ls,shrinkA=0,shrinkB=0))
    if label: ax.text(o[0]+v[0]+off[0],o[1]+v[1]+off[1],label,color=c,fontsize=fs,weight='bold')
def axes2d(ax,xl,yl,grid=True):
    ax.set_xlim(*xl);ax.set_ylim(*yl);ax.set_aspect('equal');ax.axhline(0,color=GRAY,lw=0.8);ax.axvline(0,color=GRAY,lw=0.8)
    if grid: ax.grid(True,color='#e5e7eb',lw=0.7)
    ax.set_axisbelow(True)
    for s in ('top','right','left','bottom'): ax.spines[s].set_visible(False)
def box(ax,x,y,w,h,t,c,fs=11,fc='white'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.1',ec=c,fc=fc,lw=2))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,color='#111827')
def arr(ax,x1,y1,x2,y2,c=GRAY):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='-|>',color=c,lw=1.8))
