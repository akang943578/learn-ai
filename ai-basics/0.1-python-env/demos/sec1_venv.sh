#!/usr/bin/env bash
# 对应文章:第一节「本机搭环境的完整过程」。
# 来源:文章第一节的 bash 代码块,去掉了提示符 $ 和输出行,命令和顺序原样。
# 运行:在任意空目录下 bash sec1_venv.sh(Linux / macOS)。会建一个 demo-env 目录,并联网装 tqdm,
#       看完可以直接删掉 demo-env。Windows 上激活命令是 demo-env\Scripts\activate,本脚本不适用。
python3 -m venv demo-env
ls demo-env

which python3            # 激活前

source demo-env/bin/activate
which python             # 激活后:指向环境内部

pip list                 # 新环境几乎是空的

pip install tqdm
pip freeze

deactivate
which python3            # 回到原来的 Python
