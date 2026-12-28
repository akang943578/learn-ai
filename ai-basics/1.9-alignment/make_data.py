# 对应文章:第二节 2.1 小节(40 条自编问答,32 训练 8 测试)。
# 来源:写文章时的原始脚本;输出路径从当前目录改成 data/sft_data.json。
# 运行:在 ai-basics/1.9-alignment 下 python make_data.py
# 输入:无。会覆盖 data/sft_data.json(内容和仓库里的一样)。
# 自己编的小数据:48 条指令-回答对,前 40 条训练,后 8 条测试(不参与训练)
import json, random
pairs = []
caps = [("France","Paris"),("Japan","Tokyo"),("Italy","Rome"),("Spain","Madrid"),
        ("Germany","Berlin"),("Egypt","Cairo"),("Canada","Ottawa"),("China","Beijing"),
        ("Russia","Moscow"),("Greece","Athens")]
for c, a in caps:
    pairs.append((f"What is the capital of {c}?", f"The capital of {c} is {a}."))
plur = [("cat","cats"),("box","boxes"),("child","children"),("mouse","mice"),
        ("city","cities"),("dog","dogs"),("knife","knives"),("foot","feet"),
        ("bus","buses"),("tooth","teeth")]
for w, p in plur:
    pairs.append((f"Give the plural of the word '{w}'.", f"The plural of '{w}' is '{p}'."))
opp = [("hot","cold"),("big","small"),("up","down"),("fast","slow"),("happy","sad"),
       ("old","young"),("open","closed"),("light","dark"),("early","late"),("rich","poor")]
for w, o in opp:
    pairs.append((f"Give the opposite of the word '{w}'.", f"The opposite of '{w}' is '{o}'."))
add = [(2,3),(4,5),(1,6),(7,2),(3,3),(8,1),(5,4),(6,2),(9,0),(2,2)]
for a, b in add:
    pairs.append((f"What is {a} plus {b}?", f"{a} plus {b} is {a+b}."))
# 每类 10 条:每类留 2 条作测试(共 8 条),其余 32 条训练
train, test = [], []
for k in range(4):
    grp = pairs[k*10:(k+1)*10]
    train += grp[:8]; test += grp[8:]
fmt = lambda i, r: {"instruction": i, "response": r}
json.dump({"train":[fmt(*p) for p in train], "test":[fmt(*p) for p in test]},
          open("data/sft_data.json","w"), indent=1, ensure_ascii=False)
print(len(train), len(test))
