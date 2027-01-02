"""固定一张照片，只加一句候选。运行：python add_candidate.py 待识别的照片.jpg"""
import argparse

import torch
from PIL import Image
from torch.nn.functional import normalize
from transformers import CLIPModel, CLIPProcessor

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('photo')
args = parser.parse_args()

name = 'openai/clip-vit-base-patch32'
model = CLIPModel.from_pretrained(name).eval()
processor = CLIPProcessor.from_pretrained(name)
old_prompts = ['a photo of a cat.', 'a photo of a giraffe.']
new_prompt = 'a photo of a zebra.'


def encode_text(prompts):
    inputs = processor(text=prompts, padding=True, return_tensors='pt')
    sentence = model.text_model(**inputs).pooler_output
    return normalize(model.text_projection(sentence), dim=-1)


with Image.open(args.photo) as photo, torch.inference_mode():
    pixels = processor(images=photo.convert('RGB'), return_tensors='pt').pixel_values
    image = model.vision_model(pixel_values=pixels).pooler_output
    unit_image = normalize(model.visual_projection(image), dim=-1)
    old_scores = (unit_image @ encode_text(old_prompts).T)[0]
    zebra_score = (unit_image @ encode_text([new_prompt]).T)[0]
    new_scores = torch.cat([old_scores, zebra_score])

for prompts, scores in [(old_prompts, old_scores), (old_prompts + [new_prompt], new_scores)]:
    for prompt, score in zip(prompts, scores):
        print(f'{prompt} {score.item():.6f}')
    print('第一名：', prompts[scores.argmax().item()])
