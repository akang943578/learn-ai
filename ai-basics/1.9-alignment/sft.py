# 对应文章:第二节 2.4、2.5 小节,也是第四节 DPO 的起点。
# 来源:写文章时的原始脚本加了自动选设备(有 GPU 用 cuda),关了进度条,删了 HF_HUB_OFFLINE;数据改读 data/。
# 运行:在 ai-basics/1.9-alignment 下 python sft.py mask(对照组 nomask)
# 输入:gpt2 权重、data/sft_data.json;CPU 约 9 分钟,Colab T4 约 30 秒。
# 1.9 SFT:在 gpt2 上用 32 条自编指令-回答对做监督微调
# 用法:python sft.py mask   (只算回答部分的损失,存 sft_model/)
#       python sft.py nomask (提示词部分也算损失,对照组,不存模型)
import os, sys, json, time, random, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.utils import logging as hflog
hflog.disable_progress_bar()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("设备:", DEV)
torch.manual_seed(0); random.seed(0); torch.set_num_threads(2)
MASK = sys.argv[1] == "mask"
STEPS, BS, LR = 60, 8, 5e-5

tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").to(DEV)
data = json.load(open("data/sft_data.json"))
PROMPT = "### Instruction:\n{}\n### Response:\n"

def encode(ex, mask=True):
    p = tok(PROMPT.format(ex["instruction"])).input_ids
    r = tok(ex["response"] + tok.eos_token).input_ids
    ids = p + r
    labels = ([-100] * len(p) if mask else p) + r   # -100:这个位置不计损失
    return ids, labels

def batch(exs, mask=True):
    enc = [encode(e, mask) for e in exs]
    L = max(len(i) for i, _ in enc)
    ids = torch.full((len(enc), L), tok.eos_token_id)
    lab = torch.full((len(enc), L), -100)        # 补齐的位置也不计损失
    att = torch.zeros((len(enc), L), dtype=torch.long)
    for k, (i, l) in enumerate(enc):
        ids[k, :len(i)] = torch.tensor(i); lab[k, :len(l)] = torch.tensor(l)
        att[k, :len(i)] = 1
    return ids.to(DEV), lab.to(DEV), att.to(DEV)

@torch.no_grad()
def resp_loss(exs):
    # 测试集上「回答部分」的平均交叉熵(两组都用同一个口径比)
    model.eval(); ids, lab, att = batch(exs, mask=True)
    return model(input_ids=ids, attention_mask=att, labels=lab).loss.item()

@torch.no_grad()
def gen(ex):
    model.eval()
    ids = tok(PROMPT.format(ex["instruction"]), return_tensors="pt").input_ids.to(DEV)
    out = model.generate(ids, max_new_tokens=20, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

if MASK:  # 打印一条样本的 token 和标签,给正文做例子
    ids, labels = encode(data["train"][24])
    print("样本:", repr(PROMPT.format(data["train"][24]["instruction"])
                       + data["train"][24]["response"]))
    for k, (i, l) in enumerate(zip(ids, labels)):
        print(f"{k:2d} {tok.decode([i])!r:16} label={l}")

test = data["test"]
print(f"训练前 测试集回答损失 {resp_loss(test):.4f}")
before = [gen(e) for e in test] if MASK else None

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
losses, t0 = [], time.time()
for step in range(STEPS):
    model.train()
    exs = random.sample(data["train"], BS)
    ids, lab, att = batch(exs, MASK)
    loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
    opt.zero_grad(); loss.backward(); opt.step()
    losses.append(loss.item())
    if step % 10 == 0 or step == STEPS - 1:
        print(f"step {step:2d} loss {loss.item():.4f} {time.time()-t0:.0f}s")
print(f"训练后 测试集回答损失 {resp_loss(test):.4f}")
tag = "mask" if MASK else "nomask"
json.dump(losses, open(f"loss_{tag}.json", "w"))
if MASK:
    after = [gen(e) for e in test]
    json.dump([{"instruction": e["instruction"], "before": b, "after": a}
               for e, b, a in zip(test, before, after)],
              open("gen_compare.json", "w"), indent=1)
    for e, b, a in zip(test, before, after):
        print("指令:", e["instruction"])
        print("  前:", repr(b[:56])); print("  后:", repr(a[:56]))
    model.save_pretrained("sft_model"); tok.save_pretrained("sft_model")
    print("已保存 sft_model/")
