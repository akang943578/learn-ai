# 对应文章:2.1 第二节,准备 CIFAR-10 数据。
# 来源:写文章时的原始脚本;数据是 Hugging Face 数据集 uoft-cs/cifar10 的 parquet。
# 运行:先下载 data/train.parquet、data/test.parquet(见 README),再 python prep_npz.py。
# 输入:data/*.parquet;输出 data/train.npz(5 万张)、data/test.npz(1 万张)。
import io, numpy as np, pandas as pd
from PIL import Image
for s in ['train', 'test']:
    d = pd.read_parquet(f'data/{s}.parquet')
    X = np.stack([np.array(Image.open(io.BytesIO(b['bytes'])).convert('RGB')) for b in d['img']])
    np.savez(f'data/{s}.npz', x=X, y=d['label'].values.astype(np.int64))
    print(s, X.shape, np.bincount(d['label'].values))
