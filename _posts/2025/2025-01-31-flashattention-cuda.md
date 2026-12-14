---
layout: article
title: "Implementing FlashAttnetion V1 naively"
category: "mlsys"
tag: "mlsys"
comment: true
key: 20250127
mathjax: true
---

### Warning
This is not a comprehensive tutorial. It's more a note for myself to write what descisions I made while implementing naive FlashAttention V1. So sadly this also describes my limitation of skills.

I already posted [an introductory post about CUDA](/mlsys/2023/11/16/attention-cuda.html) a year ago. I've been not using CUDA actively after writing this post. It would be great if I continue to develop Parallel Computing since then. Anyway now I am again studying Parallel Computing. I wrote two posts about [matmul](/mlsys/2025/01/27/matmul-basics.html) and [Attention](/mlsys/2025/01/18/flash-att-mlir.html).

Now we (at least I) are ready to implement FlashAttention V1.

But, soon I realized that [the original implementation](https://github.com/Dao-AILab/flash-attention) is **very highly** optimized and I can't even understand it. Luckily, there's an easy and comprehensive [implementation in vLLM](https://github.com/vllm-project/vllm/blob/main/vllm/attention/ops/prefix_prefill.py) to refer to when I got stuck.


Implementation is [here](https://github.com/ita9naiwa/playground/blob/master/kernels/flash_attn.cu)

### Some decisions

- I used same block size for row.
- I set block_size to be `(BLOCK_SIZE, BLOCK_SIZE)`, where `BLOCK_SIZE=16`


These limitations made following implementation details.


A 16×16 block has two rows per warp because the x coordinate varies fastest. I use `tx` for the row and `ty` for the column.

```cpp
int tx = threadIdx.y;
int ty = threadIdx.x;
```

All 32 lanes participate. Width 16 makes the shuffle reduce each half-warp independently.

```cpp
float S_ij = S_ij_orig;
for (int offset = 8; offset > 0; offset >>= 1) {
  float val = __shfl_down_sync(0xffffffffu, S_ij, offset, 16);
  S_ij = fmaxf(S_ij, val);
}

if (ty == 0) {
  shared_vals[tx][0] = S_ij;
}
__syncthreads();
float max_ij = shared_vals[tx][0];
```
This makes code really messy but seems like performance decrease is not significant.


```cpp
__shared__ scalar_t Q_shared[BLOCK_SIZE][DIM_SPACE];
__shared__ scalar_t K_shared[BLOCK_SIZE][DIM_SPACE];
__shared__ scalar_t V_shared[BLOCK_SIZE][DIM_SPACE];
```

`DIM_SPACE` can be larger than `BLOCK_SIZE`, thus loading Q looks like (K, V similarly)
```cpp
for (int t = ty; t < D; t += BLOCK_SIZE) {
  int idx = blockIdx.x * N * D + i * BLOCK_SIZE * D + tx * D + t;
  Q_shared[tx][t] = Q[idx];
}
```

Also, it only handles `H <= 64`, and `N, H` to be multiples of 16.


Actually, those decisions are not decisions, rather than limitations of the implementation and my skills. I think I can fix, but implementing again will be easier. I spent a few day implementing this, and don't feel like to do right now.


### Simple performance comparison
I very simply measured performance against pytorch reference implementation.

```python
def test_perf():
    B, H, N, D = 128, 32, 64, 64
    Q = torch.randn(B, H, N, D).to(torch.float16).cuda()
    K = torch.randn(B, H, N, D).to(torch.float16).cuda()
    V = torch.randn(B, H, N, D).to(torch.float16).cuda()
    start = time.time()
    for i in range(100):
        torch._scaled_dot_product_attention_math(Q, K, V, scale=1.0)[0]
    print("Time taken for 100 iterations: ", time.time() - start)
    start = time.time()
    for i in range(100):
        flash_attention_v1(Q, K, V)
    print("Time taken for 100 iterations: ", time.time() - start)


test_perf()
```

These are host timings without explicit CUDA synchronization. They do not establish which GPU kernel ran faster.


```
Time taken for 100 iterations:  0.7478551864624023
Time taken for 100 iterations:  0.6320099830627441
```