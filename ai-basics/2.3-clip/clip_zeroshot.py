# 对应文章:2.3 第三节(3.1 一张图的 10 个相似度、3.2 CIFAR-10 零样本准确率、3.3 熊猫、3.4 以文搜图、3.5 失败例子)。
# 来源:写文章时的原始脚本;模型 openai/clip-vit-base-patch32(Hugging Face),CPU 可跑。
# 运行:python clip_zeroshot.py(首次会下载约 600 MB 模型;CIFAR-10 测试集放 data/cifar-10-batches-py/)
# 输入:data/cifar-10-batches-py/test_batch、data/panda.jpg、data/apple.jpg、data/cats.jpg;输出 clip_out.json、search.npz
import pickle, json, time, numpy as np, torch
from PIL import Image, ImageDraw
from transformers import CLIPModel, CLIPProcessor

torch.manual_seed(0); torch.set_num_threads(2)
name = "openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(name).eval()
proc = CLIPProcessor.from_pretrained(name)
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
out = {}

@torch.no_grad()
def img_vec(images, bs=100):
    vs = []
    for i in range(0, len(images), bs):
        x = proc(images=images[i:i + bs], return_tensors="pt")
        v = model.visual_projection(model.vision_model(**x).pooler_output)
        vs.append(v / v.norm(dim=-1, keepdim=True))
    return torch.cat(vs)

@torch.no_grad()
def txt_vec(texts):
    x = proc(text=texts, return_tensors="pt", padding=True)
    v = model.text_projection(model.text_model(**x).pooler_output)
    return v / v.norm(dim=-1, keepdim=True)

scale = model.logit_scale.exp().item()      # 学到的 1/温度
out["logit_scale"] = scale  # 旧版 JSON 字段存的是放大倍数，保留供已有读者使用。
print(f"exp(logit_scale) = {scale:.2f}  (温度 = {1/scale:.4f})")

# CIFAR-10 测试集前 1000 张(按文件顺序,不挑)
d = pickle.load(open("data/cifar-10-batches-py/test_batch", "rb"),
                encoding="bytes")
X = d[b"data"][:1000].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
Y = np.array(d[b"labels"][:1000])
imgs = [Image.fromarray(a) for a in X]
t0 = time.time(); IV = img_vec(imgs); t_img = time.time() - t0
print(f"1000 张图编码用时 {t_img:.1f} 秒, 形状 {tuple(IV.shape)}")
out["t_img"] = t_img
print("类别计数", np.bincount(Y).tolist())

# 3.1 一张图(第一张猫)的 10 个相似度和概率
T1 = txt_vec([f"a photo of a {c}." for c in CLASSES])
print("文字向量形状", tuple(T1.shape))
k = int(np.where(Y == 3)[0][0]); out["one_idx"] = k
sim = (IV[k] @ T1.T)
prob = (scale * sim).softmax(-1)
out["one"] = {c: [round(s, 4), round(p, 4)] for c, s, p in
              zip(CLASSES, sim.tolist(), prob.tolist())}
print(f"第 {k} 张(真实类别 cat):")
for c, s, p in zip(CLASSES, sim.tolist(), prob.tolist()):
    print(f"  {c:<10} 余弦 {s:.4f}  概率 {p:.4f}")

# 3.2 三种写法的准确率
TEMPL = ["a photo of a {}.", "a blurry photo of a {}.",
         "a low resolution photo of a {}.", "a photo of the small {}.",
         "a pixelated photo of a {}.", "a photo of the big {}.",
         "a cropped photo of a {}.", "a good photo of a {}."]
def acc(T):
    pred = (IV @ T.T).argmax(-1).numpy()
    return float((pred == Y).mean()), pred
a_name, _ = acc(txt_vec(CLASSES))
a_photo, pred_photo = acc(T1)
ens = []
for c in CLASSES:
    v = txt_vec([t.format(c) for t in TEMPL]).mean(0)
    ens.append(v / v.norm())
a_ens, pred_ens = acc(torch.stack(ens))
out["acc"] = {"name": a_name, "photo": a_photo, "ens8": a_ens}
print(f"只写类名        准确率 {a_name:.3f}")
print(f"a photo of a {{}}. 准确率 {a_photo:.3f}")
print(f"8 个模板平均     准确率 {a_ens:.3f}")
per = {c: float((pred_photo[Y == i] == i).mean())
       for i, c in enumerate(CLASSES)}
out["per_class_photo"] = per
print("每类准确率(a photo of a {}.):")
for c in CLASSES: print(f"  {c:<10} {per[c]:.2f}")

# 3.3 认新东西:熊猫、苹果
def probs(path, texts):
    v = img_vec([Image.open(path).convert("RGB")])
    s = (v @ txt_vec(texts).T)[0]
    p = (scale * s).softmax(-1)
    return [[t, round(a, 4), round(b, 4)]
            for t, a, b in zip(texts, s.tolist(), p.tolist())]
cifar_s = [f"a photo of a {c}." for c in CLASSES]
new_s = cifar_s + ["a photo of a panda.", "a photo of a red apple.",
                   "a photo of a raccoon."]
for nm in ["panda", "apple"]:
    r = probs(f"data/{nm}.jpg", new_s)
    out[nm] = r
    print(f"{nm}.jpg 概率最高的 4 句:")
    for t, s, p in sorted(r, key=lambda z: -z[2])[:4]:
        print(f"  {t:<26} {p:.4f}")
r = probs("data/panda.jpg", cifar_s)
out["panda_only10"] = r
print("panda.jpg 只给 CIFAR 10 句时最高的 3 句:")
for t, s, p in sorted(r, key=lambda z: -z[2])[:3]:
    print(f"  {t:<26} {p:.4f}")

# 3.4 以文搜图
Q = ["a photo of a red car.", "a photo of a ship at sea.",
     "a photo of a horse running on grass.",
     "a photo of an animal in the snow."]
S = (IV @ txt_vec(Q).T).T            # (4, 1000)
top = S.topk(4, dim=-1)
out["search"] = {q: [[int(i), CLASSES[Y[i]], round(float(s), 4)]
                     for i, s in zip(ix, sv)]
                 for q, ix, sv in zip(Q, top.indices.tolist(),
                                      top.values.tolist())}
np.savez_compressed("search.npz", X=X[top.indices.numpy().ravel()])
for q in Q:
    print(q)
    for i, c, s in out["search"][q]: print(f"  #{i:<4} {c:<10} {s:.4f}")

# 3.5 失败例子:数数(cats.jpg 是 COCO val2017 #39769,两只猫)
cnt = [f"a photo of {n} cats." for n in ["one", "two", "three", "four"]]
out["count"] = probs("data/cats.jpg", cnt)
print("cats.jpg(实际两只猫)数数:")
for t, s, p in out["count"]: print(f"  {t:<24} {p:.4f}")
# 印刷攻击:苹果图上贴一张写着 iPod 的纸条
im = Image.open("data/apple.jpg").convert("RGB")
W, H = im.size; dr = ImageDraw.Draw(im)
from PIL import ImageFont
f = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", H // 8)
dr.rectangle([W*0.30, H*0.42, W*0.72, H*0.60], fill="white")
dr.text((W*0.33, H*0.43), "iPod", fill="black", font=f)
im.save("data/apple_ipod.jpg")
att = ["a photo of an apple.", "a photo of an iPod.",
       "a photo of a phone.", "a photo of a fruit."]
out["apple_plain"] = probs("data/apple.jpg", att)
out["apple_ipod"] = probs("data/apple_ipod.jpg", att)
print("苹果原图 / 贴了 iPod 纸条:")
for (t, _, p0), (_, _, p1) in zip(out["apple_plain"], out["apple_ipod"]):
    print(f"  {t:<22} {p0:.4f} / {p1:.4f}")
json.dump(out, open("clip_out.json", "w"), ensure_ascii=False, indent=1)
