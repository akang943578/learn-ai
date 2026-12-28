# 对应文章:2.1 第一节,准备贯穿全节的猫图。
# 来源:写文章时的原始脚本;数据是 Hugging Face 数据集 uoft-cs/cifar10 的测试集(parquet)。
# 运行:python get_cats.py(需联网,下载约 24 MB)。
# 输入:无;输出 cats.npy(前 12 张标签为猫的测试图,12×32×32×3,uint8)。
import io, urllib.request, numpy as np, pandas as pd
from PIL import Image

URL = ("https://huggingface.co/api/datasets/uoft-cs/cifar10/"
       "parquet/plain_text/test/0.parquet")
urllib.request.urlretrieve(URL, "test.parquet")
d = pd.read_parquet("test.parquet")
idx = [i for i in range(len(d)) if d.iloc[i]["label"] == 3][:12]   # 3 = cat
X = np.stack([np.array(Image.open(io.BytesIO(d.iloc[i]["img"]["bytes"]))
                       .convert("RGB")) for i in idx])
np.save("cats.npy", X)
print("测试集下标", idx)
print("形状", X.shape, X.dtype)
