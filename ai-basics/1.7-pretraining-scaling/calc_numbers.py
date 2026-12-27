# 对应文章:第二节 2.4 小节的对账和 MFU、第四节的 6ND、GPU 小时和费用。
# 来源:原始脚本 calc_numbers.py;读写的 json 改成当前目录,其余原样。
# 运行:在 ai-basics/1.7-pretraining-scaling 下 先跑 flops_count.py,再 python calc_numbers.py
# 输入:flops_count.json;生成 calc_numbers.json(不提交)。
import json
J = json.load(open("flops_count.json"))
N, T, d, L, V = J["N"], 256, 384, 6, 65
tokB = J["B"] * J["T"]
out = {}
# 1. 手推每个字符的前向乘加
lin = {"qkv": 2 * d * 3 * d, "out": 2 * d * d, "mlp1": 2 * d * 4 * d, "mlp2": 2 * 4 * d * d}
per_layer = sum(lin.values())
head = 2 * d * V
lin_tot = L * per_layer + head
att_full = L * (2 * T * d + 2 * T * d)       # QK^T 和 A@V,按完整 T×T 算(含被掩掉的一半)
att_kaplan = 2 * L * T * d                  # Kaplan 公式 2.2 的额外项(因果平均只看一半)
fwd_hand = lin_tot + att_full
out.update(lin=lin, per_layer=per_layer, head=head, lin_tot=lin_tot, att_full=att_full,
           att_kaplan=att_kaplan, fwd_hand=fwd_hand, fwd_meas=J["fwd"] / tokB, bwd_meas=J["bwd"] / tokB)
W = (lin_tot) // 2                          # 参与矩阵乘法的权重个数
out["W_matmul"] = W
out["N_minus_W"] = N - W
tot_meas = (J["fwd"] + J["bwd"]) / tokB
out.update(sixN=6 * N, tot_meas=tot_meas, ratio=tot_meas / (6 * N),
           att_share=3 * att_full / tot_meas, kaplan_share=3 * att_kaplan / (6 * N))
# 2. 每步、全程
B, steps, sec = 64, 5000, 0.182
tok_step = B * T
out.update(tok_step=tok_step, tok_all=tok_step * steps,
           step_6N=6 * N * tok_step, step_meas=tot_meas * tok_step,
           all_6N=6 * N * tok_step * steps, all_meas=tot_meas * tok_step * steps)
T4 = 65e12
out.update(fps_6N=out["step_6N"] / sec, fps_meas=out["step_meas"] / sec,
           mfu_6N=out["step_6N"] / sec / T4, mfu_meas=out["step_meas"] / sec / T4,
           fps32_meas=out["step_meas"] / 0.507, util32_meas=out["step_meas"] / 0.507 / 8.1e12)
# 3. 大模型
models = [("GPT-3 175B", 175e9, 300e9, 3.14e23, None),
          ("Chinchilla 70B", 70e9, 1.4e12, None, None),
          ("Llama 2 7B", 7e9, 2e12, None, 184320),
          ("Llama 2 13B", 13e9, 2e12, None, 368640),
          ("Llama 2 34B", 34e9, 2e12, None, 1038336),
          ("Llama 2 70B", 70e9, 2e12, None, 1720320)]
A100 = 312e12
mfu_lit, mfu_t4 = 0.302, out["mfu_6N"]
rows = []
for name, n, D, paperC, gh in models:
    C = 6 * n * D
    r = dict(name=name, N=n, D=D, C=C, paperC=paperC, tok_per_param=D / n,
             h_lit=C / (A100 * mfu_lit) / 3600, h_t4mfu=C / (A100 * mfu_t4) / 3600,
             t4_hours=C / (T4 * mfu_t4) / 3600, paper_hours=gh)
    r["days_1024_lit"] = r["h_lit"] / 1024 / 24
    if gh:
        r["implied_mfu"] = C / (gh * 3600 * A100)
        r["usd_paper_hours"] = gh * 3.19
    rows.append(r)
out["models"] = rows
out["small_C"] = out["all_6N"]
json.dump(out, open("calc_numbers.json", "w"), indent=1)
for k, v in out.items():
    if k != "models": print(k, v)
for r in rows:
    print({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
