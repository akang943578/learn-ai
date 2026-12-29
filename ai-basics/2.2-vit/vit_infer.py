# 对应文章:2.2 第三节 3.2(分类真实图片)、3.3(CLS 注意力)、3.4(位置向量相似度)。
# 来源:写文章时的原始脚本;模型 google/vit-base-patch16-224(Hugging Face)。
# 运行:python vit_infer.py(CPU 即可,首次会下载约 330 MB 权重)。
# 输入:img/cat.jpg、img/dog.jpg、img/bike.jpg;输出 vit_out.npz 给画图脚本用。
import time, torch, numpy as np
from PIL import Image
from transformers import ViTImageProcessor, ViTForImageClassification

name = "google/vit-base-patch16-224"
proc = ViTImageProcessor.from_pretrained(name)
model = ViTForImageClassification.from_pretrained(
    name, attn_implementation="eager").eval()
n = sum(p.numel() for p in model.parameters())
print(f"参数量 {n/1e6:.1f}M")

def square(path):  # 居中裁成正方形,再缩到 224×224
    im = Image.open(path).convert("RGB")
    w, h = im.size; s = min(w, h)
    im = im.crop(((w-s)//2, (h-s)//2, (w-s)//2+s, (h-s)//2+s))
    return im.resize((224, 224), Image.BICUBIC)

out = {}
for key in ["cat", "dog", "bike"]:
    im = square(f"img/{key}.jpg")
    x = proc(images=im, return_tensors="pt")["pixel_values"]
    t0 = time.time()
    with torch.no_grad():
        r = model(pixel_values=x, output_attentions=True)
    dt = time.time() - t0
    p = r.logits.softmax(-1)[0]
    top = p.topk(3)
    print(f"[{key}] 输入 {tuple(x.shape)} 用时 {dt:.2f}s")
    for v, i in zip(top.values, top.indices):
        print(f"  {v.item():.3f}  {model.config.id2label[i.item()][:40]}")
    att = torch.stack(r.attentions)[:, 0]      # (12层, 12头, 197, 197)
    if key == "cat":
        print("每层注意力形状", tuple(att.shape[1:]))
    last = att[-1, :, 0, 1:].mean(0)           # 最后一层 CLS→196 块,头平均
    # 注意力展开(rollout):把各层注意力连乘,含残差
    eye = torch.eye(197)
    roll = eye
    for a in att:
        a = a.mean(0); a = (a + eye) / 2
        a = a / a.sum(-1, keepdim=True)
        roll = a @ roll
    print(f"  最后一层 CLS 最大一块 {last.max():.3f} "
          f"均匀应为 {1 / att.shape[-1]:.4f}")  # softmax 含 CLS,切片后没有重新归一
    out[key+"_img"] = np.array(im)
    out[key+"_last"] = last.reshape(14, 14).numpy()
    out[key+"_roll"] = roll[0, 1:].reshape(14, 14).numpy()

pos = model.vit.embeddings.position_embeddings[0, 1:].detach()  # (196,768)
print("位置向量形状", tuple(pos.shape))
pn = pos / pos.norm(dim=-1, keepdim=True)
sim = (pn @ pn.T).numpy()
out["pos_sim"] = sim
g = lambda r, c: r*14 + c
print(f"(7,7) 与 (7,8) 相邻:{sim[g(7,7), g(7,8)]:.3f}")
print(f"(7,7) 与 (7,13) 同行远:{sim[g(7,7), g(7,13)]:.3f}")
print(f"(7,7) 与 (0,7) 同列远:{sim[g(7,7), g(0,7)]:.3f}")
print(f"(7,7) 与 (0,0) 对角远:{sim[g(7,7), g(0,0)]:.3f}")
# 全体统计:同行同列 vs 其余
rr, cc = np.divmod(np.arange(196), 14)
same = (rr[:, None] == rr) | (cc[:, None] == cc)
off = ~np.eye(196, dtype=bool)
print(f"同行或同列平均 {sim[same & off].mean():.3f}")
print(f"不同行也不同列 {sim[~same].mean():.3f}")
np.savez("vit_out.npz", **out)
