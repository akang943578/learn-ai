# 对应文章:全部 6 张图(b1_bpe 到 b6_num)。
# 来源:写文章时的画图脚本 g.py。只改了数据路径(改成当前目录),并把 from base import * 改成 from fig_base import *。
# 运行:先跑 sec3_shakespeare_bpe.py、sec1_word_level.py、sec6_languages.py、sec7_train.py A/B、sec7_eval.py,
#       再在 1.2-tokenizer 目录下 PYTHONPATH=.:demos python demos/make_figures.py
# 输入:M2000.pkl、x1.json、x3.json、x5.json、x7.json。需要 matplotlib 和 Noto Sans CJK 字体。输出 b1_bpe.png 等 6 张图。
from fig_base import *
import json,pickle,sys

import matplotlib.text as mtext
_n = [0]
def chk(fig):
    _n[0] += 1
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ts = [t for t in fig.findobj(mtext.Text) if t.get_visible() and t.get_text().strip()]
    bbs = [(t, t.get_window_extent(r)) for t in ts]
    bad = []
    for i in range(len(bbs)):
        for j in range(i + 1, len(bbs)):
            a, b = bbs[i][1], bbs[j][1]
            w = min(a.x1, b.x1) - max(a.x0, b.x0)
            h = min(a.y1, b.y1) - max(a.y0, b.y0)
            if w > 2 and h > 2:
                bad.append((bbs[i][0].get_text()[:22].replace("\n", " "), bbs[j][0].get_text()[:22].replace("\n", " "), int(w), int(h)))
    print("图 %d: 文字 %d 个,重叠 %d 处" % (_n[0], len(bbs), len(bad)), bad[:6])

PAL=["#dbeafe","#fde68a","#bbf7d0","#fecaca","#e9d5ff","#fed7aa","#cffafe","#fbcfe8"]
def disp(t): return t.replace(" ","·").replace("\n","↵").replace("\t","⇥")
def tokens(ax,x0,y,toks,h=0.55,cw=0.155,pad=0.16,fs=10,start=0,marks=None,default=None):
    x=x0
    for k,t in enumerate(toks):
        d=disp(t);w=cw*len(d)+pad
        fc=default if default else PAL[(k+start)%len(PAL)]
        if marks and k in marks: fc=marks[k]
        ax.add_patch(Rectangle((x,y),w,h,fc=fc,ec="#6b7280",lw=0.8))
        ax.text(x+w/2,y+h/2,d,ha="center",va="center",fontsize=fs,family="DejaVu Sans Mono",color="#111827")
        x+=w
    return x

# ---------- F1: BPE 一步一步 ----------
rows = [("起点:11 个字节(每个字母就是一个字节)", list("aaabdaaabac"), {}, ""),
        ("第 1 次合并:最常见的相邻对是 (a,a),出现 4 次", ["aa","a","b","d","aa","a","b","a","c"], {0:"#fde68a",4:"#fde68a"}, "→ 新 token Z = aa"),
        ("第 2 次合并:最常见的相邻对是 (Z,a),出现 2 次", ["aaa","b","d","aaa","b","a","c"], {0:"#bbf7d0",3:"#bbf7d0"}, "→ 新 token Y = Za = aaa"),
        ("第 3 次合并:最常见的相邻对是 (Y,b),出现 2 次", ["aaab","d","aaab","a","c"], {0:"#fecaca",2:"#fecaca"}, "→ 新 token X = Yb = aaab")]
fig = plt.figure(figsize=(12,5.3)); ax = fig.add_axes([0,0,1,1]); ax.set_xlim(0,12); ax.set_ylim(0,5.3); ax.axis("off")
for r, (lab, tk, mk, note) in enumerate(rows):
    yt = 4.05 - r*1.3
    ax.text(0.15, yt+0.55+0.1, lab, fontsize=11, color="#111827", va="bottom", ha="left", weight="bold")
    xe = tokens(ax, 0.15, yt, tk, cw=0.2, pad=0.22, fs=12, marks=mk, default="white")
    if note: ax.text(xe+0.35, yt+0.27, note, fontsize=11, color=RED, va="center")
    ax.text(11.85, yt+0.27, "%d 个 token" % len(tk), ha="right", va="center", fontsize=11, color=GRAY)
chk(fig); fig.savefig("b1_bpe.png", bbox_inches=None); plt.close()

# ---------- F2: 同一句话,不同词表大小 ----------
M=pickle.load(open("M2000.pkl","rb"));from bpe2 import *
order=sorted(M.items(),key=lambda kv:kv[1]);V=vocab_of(M)
s="First Citizen: Before we proceed any further, hear me speak."
fig,ax=plt.subplots(figsize=(13,4.4));ax.set_xlim(0,13);ax.set_ylim(0,4.4);ax.axis("off")
cfg=[(0,"只有 256 个单字节(0 次合并)"),(100,"学了 100 次合并(词表 356)"),(500,"学了 500 次合并(词表 756)"),(2000,"学了 2000 次合并(词表 2256)")]
for r,(nm,lab) in enumerate(cfg):
    m=dict(order[:nm]);ids=encode(s,m);tk=[V[i].decode("utf-8",errors="replace") for i in ids]
    y=3.55-r*1.1
    ax.text(0,y+0.62,lab+f":{len(tk)} 个 token",fontsize=10.5,color="#111827")
    if nm==0:
        tokens(ax,0,y,tk[:60],h=0.5,cw=0.13,pad=0.08,fs=7)
    else: tokens(ax,0,y,tk,h=0.5,cw=0.115,pad=0.1,fs=8)
ax.text(0,-0.05,"·=空格。模型看到的是每个小格对应的编号,而不是字母。",fontsize=9.5,color=GRAY)
chk(plt.gcf());plt.savefig("b2_seg.png");plt.close()

# ---------- F3: 压缩率与词表 / 词级对比 ----------
x3=json.load(open("x3.json"));x7=json.load(open("x7.json"))
fig,axs=plt.subplots(1,2,figsize=(12.6,4.3))
ax=axs[0];ms=[r["merges"] for r in x3["res"]]
ax.plot(ms,[r["train_bytes_per_tok"] for r in x3["res"]],"-o",color=BLUE,label="训练集")
ax.plot(ms,[r["test_bytes_per_tok"] for r in x3["res"]],"-o",color=RED,label="测试集(没参与训练)")
ax.set_xlabel("合并次数(词表大小 = 256 + 合并次数)");ax.set_ylabel("平均每个 token 对应几个字节(越高越省)");clean(ax);ax.legend()
ax.set_title("词表越大,同样的文字需要的 token 越少")
for r in x3["res"][1:]: 
    if r["merges"] in (100,1000,2000):
        tv=r["test_bytes_per_tok"];off=(16,-15) if r["merges"]==100 else (0,-15)
        ax.annotate("%.2f"%tv,(r["merges"],tv),xytext=off,textcoords="offset points",ha="center",color=RED,fontsize=9,arrowprops=dict(arrowstyle="-",color=RED,lw=0.8))
ax=axs[1]
names=["字符级\n(词表 65)","BPE\n(词表 2256)","词级\n(词表 12569)"]
v=[1000,1000*x7["bpe_test"]/x7["test_chars"],1000*x7["test_words"]/x7["test_chars"]]
ax.bar(range(3),v,color=[GRAY,BLUE,ORG])
for k,t in enumerate(v): ax.text(k,t+12,f"{t:.0f}",ha="center",fontsize=10)
oovp=100*x7["oov"]/x7["test_words"]
ax.text(2,v[2]/2,"测试集里 %.1f%%\n的词在训练集\n里没出现过"%oovp,ha="center",va="center",color="white",fontsize=10)
ax.set_xticks(range(3));ax.set_xticklabels(names);ax.set_ylabel("每 1000 个字符需要的 token 数");clean(ax)
ax.set_title("三种切法:序列长度 与 词表大小 的取舍")
plt.tight_layout();chk(plt.gcf());plt.savefig("b3_vocab.png");plt.close()

# ---------- F4: 语言之间的 token 成本 ----------
x1=json.load(open("x1.json"));b=x1["eng_Latn"]
items=sorted(x1.items(),key=lambda kv:kv[1]["cl100k_base"]/b["cl100k_base"])
fig,ax=plt.subplots(figsize=(11.5,8.6));h=0.27
for k,(c,r) in enumerate(items):
    for j,(n,col,lab) in enumerate([("gpt2",GRAY,"gpt2(2019)"),("cl100k_base",BLUE,"cl100k_base(GPT-3.5/4)"),("o200k_base",GREEN,"o200k_base(GPT-4o 之后)")]):
        v=r[n]/b[n];ax.barh(k+(j-1)*h,v,height=h,color=col,label=lab if k==0 else None)
        if n!="gpt2": ax.text(v+0.12,k+(j-1)*h,f"{v:.1f}",va="center",fontsize=7.5,color=col)
ax.set_yticks(range(len(items)));ax.set_yticklabels([r["zh"] for c,r in items]);ax.axvline(1,color="#111827",lw=1)
ax.set_xlabel("同样内容需要的 token 数,是英语的几倍(用 FLORES-200 的 1012 句平行翻译测的)");clean(ax);ax.legend(loc="lower right")
ax.set_title("同一段话,换种语言,token 数差很多")
plt.tight_layout();chk(plt.gcf());plt.savefig("b4_lang.png");plt.close()

# ---------- F5: 训练数据里有没有这门语言 ----------
x5=json.load(open("x5.json"))
keys=list(x5.keys());fig,ax=plt.subplots(figsize=(11.5,4.6));w=0.38
a=[v["bytes"]/v["A"] for v in x5.values()];bb=[v["bytes"]/v["B"] for v in x5.values()]
ax.bar([i-w/2 for i in range(len(keys))],a,w,color=GRAY,label="只用英语训练的 BPE");ax.bar([i+w/2 for i in range(len(keys))],bb,w,color=BLUE,label="用 6 种语言训练的 BPE")
for i,(p,q) in enumerate(zip(a,bb)): ax.text(i-w/2,p+0.06,f"{p:.2f}",ha="center",fontsize=8.5,bbox=dict(fc="white",ec="none",pad=0.6));ax.text(i+w/2,q+0.06,f"{q:.2f}",ha="center",fontsize=8.5,color=BLUE,bbox=dict(fc="white",ec="none",pad=0.6))
ax.axhline(1,color=RED,ls="--",lw=1,label="1.0 = 一个字节一个 token(完全没压缩)")
ax.set_xticks(range(len(keys)));ax.set_xticklabels([v["zh"].replace("(","\n(") for v in x5.values()],fontsize=9);ax.set_ylabel("平均每个 token 对应几个字节(越高越省)");clean(ax);ax.legend(loc="upper right",bbox_to_anchor=(1,0.9))
ax.set_title("词表是从数据里学出来的:没见过的语言,几乎退化成单个字节")
plt.tight_layout();chk(plt.gcf());plt.savefig("b5_train.png");plt.close()

# ---------- F6: 数字的切法 ----------
fig,ax=plt.subplots(figsize=(11.5,4.8));ax.set_xlim(0,11.5);ax.set_ylim(0,4.8);ax.axis("off")
cs=[("1234567",["123","456","7"]),("12345+67890=80235",["123","45","+","678","90","=","802","35"]),("1000",["100","0"]),("999",["999"])]
for r,(s_,tk) in enumerate(cs):
    y=3.7-r*1.1;ax.text(0,y+0.62,f"原文:{s_}",fontsize=10);tokens(ax,0,y,tk,h=0.5,cw=0.22,pad=0.3,fs=12,start=r)
ax.text(11.4,4.6,"cl100k_base 和 o200k_base 切法相同:\n从左往右,每 3 位数字一块",ha="right",va="top",fontsize=10,color=RED)
chk(plt.gcf());plt.savefig("b6_num.png");plt.close()
print("ok")
