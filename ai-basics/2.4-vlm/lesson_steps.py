"""重做后的正文第一、四节：不加载模型，复现两段手设例子的输出。"""
from math import exp, log


def assemble_input():
    patches = [(1, 2), (2, 1)]
    question_tokens = ["词元甲", "词元乙"]
    word_table = {"词元甲": [0, 3, 1], "词元乙": [-2, 1, 0]}
    rows = [None] * len(patches)
    rows.extend(word_table[token] for token in question_tokens)
    for position, (a, b) in enumerate(patches):
        rows[position] = [a, b, a - b]
    for row in rows:
        print(row)


def learn_color_word():
    answer = "The bus in the image is white and red."
    target = answer.rstrip(".").split()[-1]
    feature, weight = 1.0, 0.0
    print("示范回答：", answer)
    for step in range(2):
        p_red = 1 / (1 + exp(-weight * feature))
        is_red = int(target == "red")
        p_target = p_red if is_red else 1 - p_red
        print(f"第 {step} 步：P({target})={p_target:.3f}，损失={-log(p_target):.3f}")
        gradient = (p_red - is_red) * feature
        weight -= gradient


if __name__ == "__main__":
    assemble_input()
    learn_color_word()
