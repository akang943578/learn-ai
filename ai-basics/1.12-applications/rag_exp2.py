# 对应文章:1.1 小节(逼模型直接给数字时它会编)、1.5 和 1.7 小节(换 3B 模型对比)。
# 来源:写文章时的原始脚本;从 rag_min.py 导入,模型名由参数传入,rag_min 的演示也会照常打印。
# 运行:colab run --gpu T4 rag_exp2.py Qwen/Qwen2.5-3B-Instruct(和 rag_min.py、docs/ 同目录)。
# 输入:docs/handbook.md。
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rag_min as R

print("\n== 不查资料,要求只给数字")
for q in ["青禾科技入职满 4 年的员工,年假有几天?只回答天数。",
          "青禾科技员工去上海出差,住宿每晚报销上限是多少元?只回答数字。"]:
    print("问:", q)
    R.show(R.chat([{"role": "user", "content": q}], 40))

print("\n== RAG top-3,另外几道题")
for q in ["去杭州出差住酒店每晚能报多少?", "我想在家上班,需要满足什么条件?",
          "上班最晚几点必须到?"]:
    a, h = R.rag(q)
    print("问:", q, " ", " ".join(f"{i}:{s}" for i, s in h))
    R.show(a)
