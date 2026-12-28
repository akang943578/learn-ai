# 对应文章:第三节 3.1 小节的例子、第四节 4.4 小节的偏好数据(48 对)。
# 来源:写文章时的原始脚本;输出路径改成 data/pref_data.json。
# 运行:在 ai-basics/1.9-alignment 下 python make_pref.py
# 输入:无。会覆盖 data/pref_data.json(内容和仓库里的一样)。
# 自编偏好数据:48 对(提示词, chosen, rejected),每类 12 对,每类留 2 对测试
# chosen:一句话、答对;rejected:啰嗦、跑题、重复三种坏风格轮流
import json
cats = []
cats.append([(f"What sound does a {a} make?", f"A {a} says {s}.", a) for a, s in [
    ("cow","moo"),("dog","woof"),("cat","meow"),("duck","quack"),("sheep","baa"),
    ("pig","oink"),("horse","neigh"),("owl","hoot"),("frog","croak"),("lion","roar"),
    ("bee","buzz"),("snake","hiss")]])
cats.append([(f"What color is a {a}?", f"A {a} is {c}.", a) for a, c in [
    ("banana","yellow"),("lemon","yellow"),("tomato","red"),("strawberry","red"),
    ("carrot","orange"),("cucumber","green"),("lime","green"),("blueberry","blue"),
    ("coconut","brown"),("plum","purple"),("cherry","red"),("pumpkin","orange")]])
days = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
mons = ["January","February","March","April","May","June","July"]
cats.append([(f"What day comes after {days[i]}?", f"{days[(i+1)%7]} comes after {days[i]}.",
              days[i]) for i in range(7)] +
            [(f"What month comes after {mons[i]}?", f"{mons[i+1]} comes after {mons[i]}.",
              mons[i]) for i in range(5)])
cats.append([(f"What is {a} times {b}?", f"{a} times {b} is {a*b}.", f"{a} times {b}")
             for a, b in [(2,3),(3,4),(2,5),(4,4),(3,3),(5,2),(6,2),(2,4),(3,5),(4,2),
                          (2,2),(5,3)]])

def bad(k, topic):
    if k % 3 == 0:   # 啰嗦:绕半天不给答案
        return (f"That is a very interesting question about {topic}. Many people have "
                f"asked this question before, and there are many things to say about "
                f"{topic}. Let me think about it for a while before I answer.")
    if k % 3 == 1:   # 跑题
        return ("I like to go to the park on sunny days. The weather is nice and "
                "the trees are green. My friend and I often walk there together.")
    return (f"{topic} {topic} {topic}. I don't know. I don't know. "   # 重复
            f"I don't know. I don't know.")

train, test, k = [], [], 0
for grp in cats:
    for j, (p, good, topic) in enumerate(grp):
        ex = {"instruction": p, "chosen": good, "rejected": bad(k, topic)}
        k += 1
        (test if j >= 10 else train).append(ex)
json.dump({"train": train, "test": test}, open("data/pref_data.json", "w"),
          indent=1, ensure_ascii=False)
print(len(train), len(test))
print(json.dumps(train[0], ensure_ascii=False, indent=1))
