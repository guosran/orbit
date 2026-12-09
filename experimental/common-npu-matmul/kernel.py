"""Generic dense dot. Numeric Task/data parameters arrive as constexpr values."""
import triton
import triton.language as tl


@triton.jit
def dot(A,B,C,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
        SAM:tl.constexpr,SAK:tl.constexpr,SBK:tl.constexpr,SBN:tl.constexpr,
        SCM:tl.constexpr,SCN:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    mi=tl.program_id(0)*BM+tl.arange(0,BM)
    ni=tl.program_id(1)*BN+tl.arange(0,BN)
    ki=tl.arange(0,BK)
    a=tl.load(A+mi[:,None]*SAM+ki[None,:]*SAK)
    b=tl.load(B+ki[:,None]*SBK+ni[None,:]*SBN)
    c=tl.dot(a,b)
    tl.store(C+mi[:,None]*SCM+ni[None,:]*SCN,c)
