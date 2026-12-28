# 对应文章:4.4 小节(把数据文件塞进脚本,方便一次性上传 Colab)。
# 来源:写文章时的辅助脚本。
# 运行:python make_bundle.py,生成 eval_min_colab.py,再 colab run --gpu T4 eval_min_colab.py。
# 输入:../docs/handbook.md、../docs/eval_set.json、eval_min.py(在 eval 目录下运行)。
import os
files = ["handbook.md", "eval_set.json"]
head = "".join(f"open({f!r}, 'w', encoding='utf-8').write("
               f"{open(os.path.join('..', 'docs', f), encoding='utf-8').read()!r})\n"
               for f in files)
open("eval_min_colab.py", "w", encoding="utf-8").write(head + open("eval_min.py", encoding="utf-8").read())
print("ok")
