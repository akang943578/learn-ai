# 对应文章:2.3 第一节 1.1(固定类别分类器遇到类别表里没有的东西)。
# 来源:写文章时的原始脚本;模型是 torchvision 自带的 ImageNet 预训练 ResNet-18。
# 运行:python fixed_class.py giraffe.jpg(CPU 几秒;第一次会下载约 45 MB 权重)。
# 输入:一张图片;giraffe.jpg 来自 Wikimedia Commons,Giles Laurent 摄,CC BY-SA 4.0。
import sys
import torch
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights

w = ResNet18_Weights.IMAGENET1K_V1
model = resnet18(weights=w).eval()
cats = w.meta["categories"]
print("类别数:", len(cats))
print("类别表里有没有 giraffe:", any("giraffe" in c for c in cats))

img = Image.open(sys.argv[1]).convert("RGB")
x = w.transforms()(img).unsqueeze(0)          # [1, 3, 224, 224]
print("输入形状:", tuple(x.shape))
with torch.no_grad():
    p = model(x).softmax(-1)[0]               # 1000 个概率,和为 1
top = p.topk(3)
for v, i in zip(top.values, top.indices):
    print(f"{cats[i]:<22s} {v.item():.3f}")
print(f"前 3 名合计: {top.values.sum().item():.3f}")
