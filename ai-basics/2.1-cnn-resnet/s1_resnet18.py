# 对应文章:2.1 第一节 1.7(训练好的网络第 1 层核、各层特征图、感受野)。
# 来源:写文章时的原始脚本;权重是 torchvision 自带的 ImageNet 预训练 resnet18。
# 运行:python s1_resnet18.py(CPU 约 10 秒,首次会下载约 45 MB 权重)。
# 输入:cats.npy(get_cats.py 生成);输出 feats.npz 给 fig/f_features.py 画图。
import numpy as np, torch, torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()
img = np.load("cats.npy")[0]
x = torch.tensor(img).permute(2, 0, 1).float()[None] / 255
x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
x = (x - mean) / std
print("输入", tuple(x.shape[1:]))
print("conv1 权重", tuple(m.conv1.weight.shape))

out = {}
with torch.no_grad():
    h = m.relu(m.bn1(m.conv1(x))); out["conv1"] = h
    h = m.maxpool(h)
    for name in ["layer1", "layer2", "layer3", "layer4"]:
        h = getattr(m, name)(h); out[name] = h
    p = m.fc(torch.flatten(m.avgpool(h), 1)).softmax(-1)[0]
for k, v in out.items():
    print("%-7s 形状 %s" % (k, tuple(v.shape[1:])))
cats = list(range(281, 286))              # ImageNet 里 281~285 是 5 种家猫
names = ResNet18_Weights.IMAGENET1K_V1.meta["categories"]
top = p.topk(3)
for s, i in zip(top.values, top.indices):
    print("预测 %-16s %.3f" % (names[i], s.item()))
print("5 种猫概率合计 %.3f" % p[cats].sum().item())

# 每层挑激活总量最大的 4 个通道
sel = {k: v[0].mean((1, 2)).topk(4).indices.numpy() for k, v in out.items()}
np.savez("feats.npz", w1=m.conv1.weight.detach().numpy(),
         **{k: out[k][0, sel[k]].numpy() for k in out})

# 感受野:每个输出格在输入上能看到多宽(只算卷积和池化)
stages = [("conv1", [(7, 2)]), ("maxpool", [(3, 2)]),
          ("layer1", [(3, 1)] * 4), ("layer2", [(3, 2)] + [(3, 1)] * 3),
          ("layer3", [(3, 2)] + [(3, 1)] * 3),
          ("layer4", [(3, 2)] + [(3, 1)] * 3)]
rf, jump = 1, 1
for name, convs in stages:
    for k, s in convs:
        rf += (k - 1) * jump; jump *= s
    print("感受野 %-7s 宽 %3d 像素, 相邻格相隔 %2d" % (name, rf, jump))
