# 对应文章:2.5 小节(在 Colab T4 上运行)。
# 来源:写文章时的辅助脚本。
# 运行:python make_bundle.py,生成 colab_bundle.py,再 colab run --gpu T4 colab_bundle.py。
# 输入:同目录的 tools_lib.py、tools_min.py、docs/handbook.md。
import os
H = os.path.dirname(os.path.abspath(__file__))
files = {p: open(os.path.join(H, p), encoding="utf-8").read()
         for p in ["tools_lib.py", "tools_min.py", "docs/handbook.md"]}
out = ["import os, sys, runpy", "os.makedirs('docs', exist_ok=True)",
       f"FILES = {files!r}",
       "for p, s in FILES.items(): open(p, 'w', encoding='utf-8').write(s)",
       "sys.path.insert(0, os.getcwd())", "sys.argv = ['tools_min.py'] + sys.argv[1:]",
       "_ = runpy.run_path('tools_min.py', run_name='__main__')"]
open(os.path.join(H, "colab_bundle.py"), "w", encoding="utf-8").write("\n".join(out) + "\n")
