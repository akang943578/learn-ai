# 对应文章:第四节「矩阵乘法与 einsum」。
# 来源:文章第四节的五个代码块(矩阵乘法、mm_loop、三种写法对比、einsum、批量注意力分数),按顺序合并,只补了 import。
# 运行:在 0.2-tensors 目录下 python demos/sec4_matmul_einsum.py
# 输入:无。
import torch

A = torch.arange(6.).reshape(2,3); Bm = torch.arange(12.).reshape(3,4)
print((A@Bm).shape, A@Bm)

def mm_loop(A, B):
    n, k = A.shape; k2, m = B.shape; out = torch.zeros(n, m)
    for i in range(n):
        for j in range(m):
            s = 0.
            for t in range(k): s += A[i,t]*B[t,j]
            out[i,j] = s
    return out

print(torch.allclose(mm_loop(A,Bm), A@Bm))                   # 三重循环
print((A[:,:,None]*Bm[None,:,:]).sum(1).equal(A@Bm))         # 广播再求和
print(torch.einsum('ik,kj->ij', A, Bm).equal(A@Bm))          # einsum

print(torch.einsum('ij->ji', A).shape)                       # 转置
print(torch.einsum('ij->', A))                               # 全部求和
print(torch.einsum('i,i->', torch.arange(3.), torch.arange(3.)))  # 点积

Q = torch.randn(2,4,5,8); K = torch.randn(2,4,5,8)
s1 = torch.einsum('bhid,bhjd->bhij', Q, K)
s2 = Q @ K.transpose(-2,-1)
print(s1.shape, torch.allclose(s1,s2,atol=1e-5))
