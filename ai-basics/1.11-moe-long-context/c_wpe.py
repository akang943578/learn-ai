# 对应文章:4.4 小节(1.6 的 wpe 只有 256 行;GPT-2 的 wpe 1024 行,按位置段看损失,再喂 1025 个 token)。
# 来源:写文章时的原始脚本;路径改成相对,tinyshakespeare 读当前目录的 input.txt。
# 运行:先 bash ../1.6-gpt-from-scratch/get_data.sh 在本目录得到 input.txt,再 python c_wpe.py
# 输入:input.txt、gpt2 权重(首次运行自动下载)。CPU 约几分钟,内存要留 3 GB 以上。
import torch,sys,math,os
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','1.6-gpt-from-scratch'))
from gpt_clean import GPT
m=GPT(65).eval()
for n in (256,257):
    try: print(n,tuple(m(torch.zeros(1,n,dtype=torch.long))[0].shape))
    except Exception as e: print(n,type(e).__name__,str(e)[:80])
from transformers import GPT2LMHeadModel,GPT2TokenizerFast
tok=GPT2TokenizerFast.from_pretrained('gpt2');g=GPT2LMHeadModel.from_pretrained('gpt2').eval()
print("wpe",tuple(g.transformer.wpe.weight.shape))
ids=tok(open('input.txt').read()[:400000])['input_ids']
N=1024;nb=len(ids)//N-1;nb=min(nb,12);print("blocks",nb)
X=torch.tensor(ids[:nb*N]).view(nb,N)
nb=8;X=X[:nb]
ls=[]
with torch.no_grad():
    for i in range(nb):
        lg=g(X[i:i+1]).logits[0,:-1]
        ls.append(torch.nn.functional.cross_entropy(lg,X[i,1:],reduction='none'))
loss=torch.stack(ls).mean(0)
print("块数",nb)
segs=[(0,1),(1,8),(8,64),(64,256),(256,512),(512,768),(768,1023)]
print("位置段 平均损失")
for a,b in segs: print(f"{a}-{b-1}",round(loss[a:b].mean().item(),3))
try: g(torch.zeros(1,1025,dtype=torch.long))
except Exception as e: print(type(e).__name__,str(e)[:200])
