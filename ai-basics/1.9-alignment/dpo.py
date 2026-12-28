# 对应文章:第四节 4.3 小节「在 SFT 模型上做一轮 DPO」。
# 来源:写文章时在 Colab 上跑的脚本;去掉了写作机器上的模型路径,数据改读 data/。
# 运行:在 ai-basics/1.9-alignment 下先 python sft.py mask,再 python dpo.py
# 输入:sft.py 存的 sft_model/、data/pref_data.json;T4 上约 30 秒,CPU 上没完整跑过。
# 1.9 DPO:手写 DPO 损失,在 SFT 模型上用 40 对自编偏好数据训练
# 起点:sft.py 存的 sft_model/(没有就退回 gpt2,打印会写明)
import os, sys, json, time, random, torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.utils import logging as hflog
hflog.disable_progress_bar()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("设备:", DEV)
torch.manual_seed(0); random.seed(0); torch.set_num_threads(2)
BETA, STEPS, BS, LR = 0.1, 60, 8, 1e-5
START = "sft_model"
if not os.path.exists(os.path.join(START, "config.json")):
    START = sys.argv[1] if len(sys.argv) > 1 else "gpt2"
print("起点模型:", START)
tok = AutoTokenizer.from_pretrained(START)
policy = AutoModelForCausalLM.from_pretrained(START).to(DEV)          # 要训练的
ref = AutoModelForCausalLM.from_pretrained(START).to(DEV).eval()      # 冻结的参考
for p in ref.parameters(): p.requires_grad_(False)
data = json.load(open("data/pref_data.json"))
PROMPT = "### Instruction:\n{}\n### Response:\n"

def encode(prompt, answer):
    p = tok(PROMPT.format(prompt)).input_ids
    r = tok(answer + tok.eos_token).input_ids
    return p + r, [0] * len(p) + [1] * len(r)   # 1 = 回答里的 token

def batch(exs, key):
    enc = [encode(e["instruction"], e[key]) for e in exs]
    L = max(len(i) for i, _ in enc)
    ids = torch.full((len(enc), L), tok.eos_token_id)
    msk = torch.zeros((len(enc), L)); att = torch.zeros((len(enc), L), dtype=torch.long)
    for k, (i, m) in enumerate(enc):
        ids[k, :len(i)] = torch.tensor(i); msk[k, :len(m)] = torch.tensor(m, dtype=torch.float)
        att[k, :len(i)] = 1
    return ids.to(DEV), msk.to(DEV), att.to(DEV)

def seq_logp(model, ids, msk, att):
    # 整段回答的 log 概率 = 回答里每个 token 的 log 概率相加
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1]
    logp = torch.log_softmax(logits, -1)
    tok_logp = logp.gather(-1, ids[:, 1:, None]).squeeze(-1)  # 每个位置"真实下一个 token"的 log 概率
    return (tok_logp * msk[:, 1:]).sum(-1)                     # 只加回答部分

def dpo_loss(exs):
    w, l = batch(exs, "chosen"), batch(exs, "rejected")
    pw, pl = seq_logp(policy, *w), seq_logp(policy, *l)
    with torch.no_grad():
        rw, rl = seq_logp(ref, *w), seq_logp(ref, *l)
    margin = BETA * ((pw - rw) - (pl - rl))     # 隐式奖励差
    return -F.logsigmoid(margin).mean(), margin, pw, pl

@torch.no_grad()
def evaluate(exs):
    policy.eval()
    loss, m, pw, pl = dpo_loss(exs)
    return loss.item(), m.mean().item(), (m > 0).float().mean().item(), \
           pw.mean().item(), pl.mean().item()

@torch.no_grad()
def gen(model, ex):
    ids = tok(PROMPT.format(ex["instruction"]), return_tensors="pt").input_ids.to(DEV)
    out = model.generate(ids, max_new_tokens=24, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

test = data["test"]
hist = {"step": [], "train_loss": [], "test_margin": [], "test_acc": []}
r = evaluate(test)
print("训练前 测试集: 损失 %.4f 奖励差 %+.4f 准确率 %.3f" % r[:3])
print("  logp(chosen) %.2f logp(rejected) %.2f" % r[3:])
hist["step"].append(0); hist["train_loss"].append(None)
hist["test_margin"].append(r[1]); hist["test_acc"].append(r[2])

opt = torch.optim.AdamW(policy.parameters(), lr=LR, weight_decay=0.0)
if DEV == "cuda": torch.cuda.synchronize()
t0 = time.time()
for step in range(1, STEPS + 1):
    policy.train()
    exs = random.sample(data["train"], BS)
    loss, m, _, _ = dpo_loss(exs)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 5 == 0:
        r = evaluate(test)
        hist["step"].append(step); hist["train_loss"].append(loss.item())
        hist["test_margin"].append(r[1]); hist["test_acc"].append(r[2])
        print(f"step {step:2d} 训练损失 {loss.item():.4f} 测试奖励差 {r[1]:+.3f}"
              f" 准确率 {r[2]:.3f} {time.time()-t0:.1f}s")
if DEV == "cuda": torch.cuda.synchronize()
print(f"训练 {STEPS} 步(含每 5 步评估)用时 {time.time()-t0:.1f}s")
r = evaluate(test)
print("训练后 测试集: 损失 %.4f 奖励差 %+.4f 准确率 %.3f" % r[:3])
print("  logp(chosen) %.2f logp(rejected) %.2f" % r[3:])
rt = evaluate(data["train"])
print("训练后 训练集: 损失 %.4f 奖励差 %+.4f 准确率 %.3f" % rt[:3])
json.dump(hist, open("dpo_hist.json", "w"), indent=1)

rows = []
for e in test:
    b, a = gen(ref, e), gen(policy.eval(), e)
    rows.append({"instruction": e["instruction"], "before": b, "after": a})
    print("提示:", e["instruction"])
    print("  前:", repr(b[:60])); print("  后:", repr(a[:60]))
json.dump(rows, open("dpo_gen.json", "w"), indent=1, ensure_ascii=False)
print(f"总用时 {time.time()-t0:.1f}s")
