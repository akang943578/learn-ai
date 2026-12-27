# 对应文章:2.2 小节 CausalSelfAttention,说明为什么分头后要 transpose(1, 2)。
# 来源:文章 2.2 小节的代码块,原样。
# 运行:python demos/sec2_2_transpose.py(不需要 input.txt)。
import torch
torch.manual_seed(0)
q = torch.randn(2, 8, 6, 64); k = torch.randn(2, 8, 6, 64)   # (段, 字符, 头, 64)
print("不交换:", (q @ k.transpose(-2, -1)).shape)
qt, kt = q.transpose(1, 2), k.transpose(1, 2)                  # (段, 头, 字符, 64)
a = qt @ kt.transpose(-2, -1)
print("交换后:", qt.shape, "打分:", a.shape)
print("和单独算第 1 段第 3 个头一致:", torch.allclose(a[0, 2], q[0, :, 2, :] @ k[0, :, 2, :].T, atol=1e-5))
m = torch.tril(torch.ones(4, 4)); print("掩码", m.shape, "->", m.view(1, 1, 4, 4).shape)
