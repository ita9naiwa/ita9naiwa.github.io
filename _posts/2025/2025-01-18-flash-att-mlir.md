---
layout: article
title: "Flash Attention Idea"
category: "mlsys"
tag: "mlsys"
comment: true
key: 20250118
mathjax: true
---

This post is basically a commentary, or more introductory version of this [gist](https://gist.github.com/Groverkss/7c5eccc6547c8d6c817a263c1d9c7bc9). I added some which helped me to understand the article, but more verbosity and confusion may be introduced. Thanks to [Kunwar Grover](https://github.com/Groverkss) for making a great tutorial on FlashAttention and mlir.linalg.

The goal of this post is to provide conceptual understanding of FlashAttention for people who have no or little background of High Performance Computing. (like me).

### Parallel, Reduction Loops
> I've seen these often but never studied deeply, and I couldn't find great references so this is mostly my memory-based. It might be inaccurate.

#### Parallel - Parallelizable loop

```python
# a = log(a)
a = list(range(1, 101))
for i in range(100):
    a[i] = log(a[i])
```

Inside the loop, each write doesn't conflict (no race condition). If we have 100 threads, this for loop is completely parallelizable. This kind of loop is called `Parallel`.

#### Reduction - Reducing dimension

```python
# s = sum(a)
a = [0, 1, 2, ..., 99]
s = 0
for i in range(100):
    s += a[i]
```

This kind of `Reduction` is somewhat parallelizable, but with some constraints.

- Parallalization approach 1
Place a mutex on  `s` allowing only one thread to write to `s` at a time. If computation per thread is large, it would be useful but for a simple sum it can be inefficient.

- Parallelization approach 2
Addition is associative in exact arithmetic. Floating-point rounding can change the result.
`a + b + c + d = ((a + b) + (c + d))`

- Realization 1
```
s = 0
s += a[0]
s += a[1]
...
s += a[99]
```
It requires `O(n)` sequential addition.

- Realization 2

```
// chunk 1
tmp_1, ..., tmp_50 = 0,0, ..., 0
tmp_1 = a[0] + a[1]
tmp_2 = a[2] + a[3]
...
tmp_50 = a[98] + a[99]


// chunk 2
new_tmp_1, new_tmp_2 = ..., new_tmp_25 = 0, 0, ..., 0
new_tmp_1 = tmp_1 + tmp_2
new_tmp_2 = tmp_3 + tmp_4
...
new_tmp_25 = tmp_49 + tmp_50

... until it reduces to a single summation.
```

Operations in each chunk can run in parallel. The total number of operations is still `O(n)`.
However, operations in each chunk don't overlap and can be parallelized and the number of chunk call `O(logn)`.
In short, Reduction also can be parallelized but with some constraints.
For example, Operations like `Sum`, `Min`, `Max` are `Reduction`.

#### Note
>  I use sequential notation for reduction loops to illustrate logic. Actual implementations often parallelize them.

### Attention(Q, K, V) = Softmax(score_mod(Q @ K.T)) @ V

Here, `@` denotes matrix multiplication.

```
    Attention(Q, K, V) = Softmax(score_mod(Q @ K.T)) @ V
```

The function `score_mod` includes different forms of attention:

1. masked(causal) attention
```
    score_mod = mask_func(dim0, dim1) ? x : -inf
```
where mask_func = arbitrary binary function to say it's masked or not.

2. Scale

```
    score_mod = x / scale
```

multiple score modification can be applied. For example, it's common to apply both Scale and causal mask. So all you need to remember is that Attention procedure is calculated by following order:

1. matmul
1. (Optional) score modifiers
1. softmax
1. matmul

Assume finite scores and at least one key per query in the pseudocode. For simplicity, we omit `score_mod` in examples below. It's relatively to apply score modification since they're elementwise function and can run in parallel easily.

### matmul

Matrix Multiplication, as you know, is presented in `3-nested loops`

`C = A @ B`
- `A: M by K` matrix
- `B: K by N` matrix
- `C: M by N` matrix

```python
    for i in range(M): # Parallel Loop
        for j in range(N): # Parallel Loop
            C[i][j] = 0
            for k in range(K): # Reduction Loop
                C[i][j] += A[i][k] * B[k][j]
```

or, it can be written `sum of outer products`.

```python
    C[:][:] = 0
    for k in range(K): # Reduction Loop
        C += outerProduct(A[:, k], B[k, :])
```

To me, at first glimpse, this `sum-of-outer-products` view looks strange, but it offers tiling and cache friendly optimizations. For example, we can split C into 4 subblocks and perform matmul in smaller tiles (more cache hit against C and A, B). Further decomposing `outerProduct` is somewhat implementation detail and also related to the outer reduction loop. In the rest of this post, we use `sum-of-outer-products` view of matrix multiplication. How inner `outerProduct` is decomposed is omitted, otherwise mentioned.

### softMax

`softmax(v)`
```python
    n = len(v)
    s = 0
    y = [0 for _ in range(n)]
    for i in range(n): # Reduction Loop
        y[i] = exp(v[i])
        s += y[i]
    for i in range(n): # Parallel Loop
        y[i] = y[i] / s
    return y
```

While straightforward, this can overflow if exp(v[i]) is large.


#### safeSoftmax

`exp(v)` can be really large. `Max<FP16>() ~= 65504` and `ln(65504) ~= 11.09`, so overflow can occur very easily. One solution is to bound `exp` function by `exp(v - max(v))`.

`safeSoftmax(v)`
```python
    n = len(v)
    y = [0] * n
    m = -inf
    for i in range(n): # Reduction Loop
        m = max(m, v[i])

    s = 0
    for i in range(n): # Reduction Loop
        y[i] = exp(v[i] - m)
        s += y[i]

    for i in range(n): # Parallel Loop
        y[i] = y[i] / s

    return y
```

Since `-inf <= v_i - m <= 0`, `exp` value is always bounded between 0 and 1. One problem of SafeSoftmax is that there are three loops and two of these loops are Reduction loops, which is usually slower than parallel loop.

### fastSafeSoftmax
Proposed in https://arxiv.org/abs/1805.02867, FastSafeSoftmax merges two loop blocks:

`fastSafeSoftmax(v)`
```python
    m, d = -inf, 0
    for x in v:
        new_m = max(m, x)
        d = d * exp(m - new_m) + exp(x - new_m)
        m = new_m
    y = [exp(x - m) / d for x in v]
    return y
```

### Attention
Let's go back to the Attention Operation.
I just assume here that readers know basic semantics of Attention.

`O = attention(Q, K, V) = softmax(Q @ K.T) @ V`

- `Q: M by K_1` matrix - `M` query vectors of size `K_1`
- `K: K_2 by K_1` matrix - `K_2` key candidates of size `K_1`
- `V: K_2 by N` matrix - `K_2` val candidates  of size `N`
- `O: M by N` matrix - `M` response vectors of size `N`

```python
    P = Q @ K.T # M by K_2 matrix
        # - unnormalized weights over K_2 candidates
    S = np.empty_like(P)
    for i in range(M): # Parallel loop
        S[i][:] = softmax(P[i][:])
    O = S @ V
    return O
```

Let's decompose the softmax operation. For each row, keep only the running maximum and the normalizer. This version still materializes both the scores and probabilities.

```python
def attention(Q, K, V):
    P = Q @ K.T                                  # 1. scores
    M, K_2 = P.shape
    m = np.full(M, -np.inf)
    d = np.zeros(M)
    for i in range(M):                           # 2. row statistics
        for j in range(K_2):
            new_m = max(m[i], P[i, j])
            d[i] = d[i] * np.exp(m[i] - new_m) + np.exp(P[i, j] - new_m)
            m[i] = new_m
    S = np.exp(P - m[:, None]) / d[:, None]     # 3. probabilities
    return S @ V                                 # 4. weighted sum
```

### FlashAttention

First, merge steps 3 and 4. With the final maximum `m` and denominator `d` for each row, we can move the division outside the sum over keys.

```python
    ret = np.zeros((M, V.shape[1]))
    for j in range(K_2):
        ret += np.outer(np.exp(P[:, j] - m), V[j])
    return ret / d[:, None]
```

Now merge in step 2. The running maximum can increase when a key arrives. Every previous weight then changes by the same factor `exp(old_m - new_m)` within its row. Apply that factor to both the numerator and denominator before adding the new contribution.

We can also compute one score column at a time. This gives a NumPy version of the online recurrence for unscaled attention.

```python
import numpy as np

def online_attention(Q, K, V):
    M = Q.shape[0]
    m = np.full(M, -np.inf)
    d = np.zeros(M)
    O = np.zeros((M, V.shape[1]))
    for j in range(K.shape[0]):
        scores = Q @ K[j]
        new_m = np.maximum(m, scores)
        rescale = np.exp(m - new_m)
        weight = np.exp(scores - new_m)
        d = d * rescale + weight
        O = O * rescale[:, None] + np.outer(weight, V[j])
        m = new_m
    return O / d[:, None]
```

In practice, FlashAttention kernels process tiles of queries and keys and keep the running statistics on chip. The full score and probability matrices never have to be written to HBM.

### Conclusion

This is a conceptual explanation of how FlashAttention fuses softmax and matrix multiplication into one loop. Real implementations split or tile these loops for hardware efficiency.

