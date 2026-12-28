# 对应文章:4.3 小节的图 kv(KV 缓存随长度)。
# 来源:写文章时的原始脚本,只加了文件头注释。
# 运行:在本目录下 cd fig; python kv.py
# 输入:无。
from base import *
from chk import chk
# KV 缓存 = 2 × 32 层 × KV头数 × 128 × T × 2 字节,批大小 1,float16
Ts = [4096, 32768, 131072]; lab = ['4K', '32K', '128K']
l2 = [2*32*32*128*T*2/2**30 for T in Ts]
l3 = [2*32*8*128*T*2/2**30 for T in Ts]
x = np.arange(3); w = 0.36
fig, ax = plt.subplots(figsize=(7.5, 4.3))
b1 = ax.bar(x-w/2, l2, w, color=RED, label='Llama 2 7B(32 份 K、V)')
b2 = ax.bar(x+w/2, l3, w, color=BLUE, label='Llama 3 8B(8 份 K、V)')
for b, v in list(zip(b1, l2)) + list(zip(b2, l3)):
    ax.text(b.get_x()+b.get_width()/2, v+1.2, f'{v:g}', ha='center', fontsize=11)
ax.axhline(13, color=GRAY, ls='--', lw=1.8)
ax.text(-0.55, 14.2, 'Llama 2 7B 权重约 13 GiB', fontsize=10.5, color='#374151')
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_xlabel('上下文长度(token)')
ax.set_ylabel('一个请求的 KV 缓存 GiB'); ax.set_ylim(0, 72)
ax.legend(fontsize=10.5, loc='upper left', bbox_to_anchor=(0.02, 0.92), frameon=False)
clean(ax); plt.tight_layout(); plt.savefig('kv.png'); chk(fig)
