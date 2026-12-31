"""重画猫图平移实验；传 --weights cnn_small.pt 可复测（使用同次训练的 --history）。"""
import argparse
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
from base import BLUE, ORG, plt
from chk import chk


CHAPTER = Path(__file__).resolve().parents[1]


def measure(images, weights, history):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    # 与 train_cnn.py 的 SmallCNN 一致；直接导入该文件会启动训练。
    def block(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1),
                             nn.BatchNorm2d(cout), nn.ReLU())

    features = nn.Sequential(block(3, 32), block(32, 32), nn.MaxPool2d(2),
                             block(32, 64), block(64, 64), nn.MaxPool2d(2),
                             block(64, 128), nn.MaxPool2d(2),
                             nn.AdaptiveAvgPool2d(1), nn.Flatten())
    model = nn.Sequential(OrderedDict(f=features, fc=nn.Linear(128, 10)))
    model.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu'))
    model.eval()
    batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor(history['mean']).view(1, 3, 1, 1)
    std = torch.tensor(history['std']).view(1, 3, 1, 1)
    with torch.inference_mode():
        probs = model((batch - mean) / std).softmax(dim=1).numpy()
    reference = history['cat_probs'][0]
    error = np.abs(probs[0] - reference['prob']).max()
    np.testing.assert_allclose(probs[0], reference['prob'], rtol=0, atol=1e-6)
    print(f"原图十项与训练记录最大绝对误差：{error:.3g}")
    return {'test_index': reference['idx'], 'epochs': history['epochs'],
            'classes': history['classes'], 'original': probs[0].tolist(),
            'right_4': probs[1].tolist()}


def draw(images, result, output):
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 4.6), width_ratios=[1, 3.8],
                             layout='constrained')
    classes = result['classes']
    maximum = max(max(result['original']), max(result['right_4'])) * 100
    ceiling = min(100, np.ceil((maximum + 5) / 10) * 10)
    for (photo, chart), image, title, key in zip(
            axes, images, ['原图', '右移 4 格'], ['original', 'right_4']):
        photo.imshow(image, interpolation='nearest')
        photo.set_title(title)
        photo.axis('off')
        values = np.array(result[key]) * 100
        bars = chart.bar(classes, values, color=[ORG if c == '猫' else BLUE for c in classes])
        chart.bar_label(bars, fmt='%.1f', fontsize=9, padding=2)
        chart.set_ylim(0, ceiling)
        chart.set_ylabel('份额（%）')
        chart.spines[['top', 'right']].set_visible(False)
    chk(fig)
    fig.savefig(output)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cats', type=Path, default=CHAPTER / 'cats.npy')
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--history', type=Path, default=CHAPTER / 'cnn_result.json')
    parser.add_argument('--data', type=Path, default=CHAPTER / 'story_shift_result.json',
                        help='无权重时读取的实测结果')
    parser.add_argument('--save-data', type=Path, help='保存本次权重复测结果')
    parser.add_argument('--output', type=Path, default=Path('story_shift_result.png'))
    args = parser.parse_args()
    original = np.load(args.cats, allow_pickle=False)[0]
    shifted = np.zeros_like(original)
    shifted[:, 4:] = original[:, :-4]
    if args.weights:
        result = measure((original, shifted), args.weights, json.loads(args.history.read_text()))
        if args.save_data:
            args.save_data.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    else:
        if args.save_data:
            parser.error('--save-data 需要同时指定 --weights')
        result = json.loads(args.data.read_text())
    draw((original, shifted), result, args.output)
