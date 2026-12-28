# 对应文章:2.2 第一节(1.1 token 数、1.3 拉平+矩阵 = 步长 16 的卷积、1.4 CLS、1.5 位置、1.6 ViT-B/16 参数)。
# 来源:写文章时的原始脚本。
# 运行:python patch.py(CPU,几秒)
# 输入:同目录 cat224.png(Wikimedia Commons Felis_catus-cat_on_snow.jpg,CC BY-SA 3.0,裁成正方形缩到 224)。
import torch, torch.nn as nn, numpy as np
from PIL import Image
torch.manual_seed(0)
x = torch.tensor(np.array(Image.open('cat224.png')), dtype=torch.float32)
x = x.permute(2, 0, 1)[None] / 255          # (1, 3, 224, 224)
print('图片', tuple(x.shape))
# 1.1 每个像素一个 token
for s in (32, 224):
    T = s * s
    print(f'{s}x{s}: token {T:,}  注意力格子 {T*T:,}')
# 1.3 切块、拉平
P, D = 16, 768
p = x.unfold(2, P, P).unfold(3, P, P)        # (1,3,14,14,16,16)
print('unfold 后', tuple(p.shape))
p = p.permute(0, 2, 3, 1, 4, 5).reshape(1, 14 * 14, 3 * P * P)
print('拉平后', tuple(p.shape))
print('第 0 块前 4 个数', [round(v, 3) for v in p[0, 0, :4].tolist()])
lin = nn.Linear(3 * P * P, D)
tok_lin = lin(p)                             # (1,196,768)
conv = nn.Conv2d(3, D, kernel_size=P, stride=P)
with torch.no_grad():                        # 让卷积用同一组权重
    conv.weight.copy_(lin.weight.view(D, 3, P, P))
    conv.bias.copy_(lin.bias)
f = conv(x)                                  # (1,768,14,14)
print('卷积输出', tuple(f.shape))
tok_conv = f.flatten(2).transpose(1, 2)      # (1,196,768)
print('两种做法', tuple(tok_lin.shape), tuple(tok_conv.shape))
print('最大差', f'{(tok_lin - tok_conv).abs().max().item():.2e}')
print('线性层参数', sum(q.numel() for q in lin.parameters()))
# 1.4 CLS,1.5 位置
cls = nn.Parameter(torch.zeros(1, 1, D))
pos = nn.Parameter(torch.randn(1, 197, D) * 0.02)
z = torch.cat([cls, tok_lin], dim=1)
print('加 CLS 后', tuple(z.shape))
z = z + pos
print('加位置后', tuple(z.shape))
# 1.6 ViT-B/16 参数(torchvision 的实现,不加载权重)
from torchvision.models import vit_b_16
m = vit_b_16(weights=None)
n = lambda mod: sum(q.numel() for q in mod.parameters())
print('ViT-B/16 总参数', f'{n(m):,}')
print('  切块投影', f'{n(m.conv_proj):,}')
print('  CLS+位置', f'{m.class_token.numel() + m.encoder.pos_embedding.numel():,}')
print('  12 层编码器', f'{n(m.encoder.layers):,}')
print('  每层', f'{n(m.encoder.layers[0]):,}')
print('  分类头', f'{n(m.heads):,}')
with torch.no_grad():
    print('输出', tuple(m(x).shape))
# 1.5 不加位置时,打乱块的顺序,CLS 的输出不变
enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(
    D, 12, 3072, dropout=0.0, batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
enc.eval()
perm = torch.randperm(196)
with torch.no_grad():
    for name, add_pos in (('不加位置', False), ('加位置', True)):
        a = torch.cat([cls, tok_lin], 1)
        b = torch.cat([cls, tok_lin[:, perm]], 1)
        if add_pos:
            a, b = a + pos, b + pos
        d = (enc(a)[0, 0] - enc(b)[0, 0]).abs().max().item()
        print(f'{name}: 打乱前后 CLS 输出最大差 {d:.2e}')
