# 对应文章:4.4 小节(整理运行输出)。
# 来源:写文章时的辅助脚本。
# 运行:python split_out.py,几秒。
# 输入:eval_min.raw(colab 的 stdout);输出 eval_min.out(文字部分)和 eval_min.json。
raw = open("eval_min.raw", encoding="utf-8").read()
text, js = raw.split("==JSON==\n", 1)
open("eval_min.out", "w", encoding="utf-8").write(text)
open("eval_min.json", "w", encoding="utf-8").write(js.strip() + "\n")
print("ok")
