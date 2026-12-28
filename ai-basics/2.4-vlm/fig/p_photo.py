# 对应文章:开头的照片 p_photo(COCO val2017 000000001000,CC BY 2.0)。
# 来源:写文章时的原始画图脚本。
# 运行:python fig/p_photo.py。
# 输入:../coco1000.jpg;输出 fig/p_photo.png。
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base import *
from chk import chk
from PIL import Image
D = os.path.dirname(os.path.abspath(__file__))
im = Image.open(os.path.join(D, '..', 'coco1000.jpg'))
fig, ax = plt.subplots(figsize=(8, 6.6))
ax.imshow(im); ax.axis('off')
ax.set_title("COCO val2017 000000001000,640×480(CC BY 2.0)", fontsize=11.5)
fig.text(0.5, 0.06, "问题:图里有几个人,他们在做什么?", ha='center', fontsize=12)
chk(fig)
fig.savefig(os.path.join(D, 'p_photo.png'))
