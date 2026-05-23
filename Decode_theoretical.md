**Hardware constants - base M4 chip:**
    * Memory bandwidth (W_hbm): 120 GB/s (LPDDR5X unified memory)
    * GPU FP32 peak: 4.4 TFLOPS
    * GPU FP16 peak: ~8.8 TFLOPS (Apple GPUs double-rate FP16 via packed math / simdgroup_matrix)
    * Hardware arithmetic intensity: alpha_hbm = 8.8e12 / 120e9 = 73 FLOPs/byte

Comparing to the references: TPU v5e in the JAX book has alpha_hbm ~ 240; A100 in the kipply post has 208. 
M4 is in a much lower-AI regime - its compute-to-bandwidth ratio is 3x lower than these accelerators, 
which has a real consequence: the crossover point between memory-bound and compute-bound is much smaller for M4.
Generation-style workloads on M4 stay memory-bound even at very modest batch sizes

Qwen3-4B architecture:
L (layers)          = 36
D (hidden_size)     = 2560
F (ffn_dim)         = 9728
N (q_heads)         = 32
K (kv_heads)        = 8    (GQA, ratio 4:1)
H (head_dim)        = 128
V (vocab)           = 151,936
tie_embeddings      = true
ffn                 = SwiGLU (gate + up + down = 3 matrices)

N.H = 4096 not equal to D=2560. So `W_Q` is `[2560 -> 4096]` and `W_O` is `[4096 -> 2560]`, not square.
Qwen3 decouples attention head dim from model dim


**KV cache per token**
KV_per_tok = 2 . L . K . H . bytes_per_elem
           = 2 . 36 . 8 . 128 . 2 (fp16)
           = 147,456 B = 144 KB/token


# Decode roofline (memory bound)

`T_step >= (P_bytes + B . S . KV_per_tok) / W_hbm `

For batch=1 (our benchmark), the relevant `P_bytes` is the actual on-disk model size at 4-bit.
MLX's `mx.quantize` default is group_size = 64, bits = 4, with fp16 scales + biases per group, therefore:
bytes/param = 4/8 + (2+2)/64 = 0.5 + 0.0625 = 0.5625 B/param

For ~4B params:
`P_bytes = 4.02e9 . 0.5625 = 2.26 GB`

S       | T_min (ms/token) | (tok/s)_max
15      | 18.8513          | 53.04664
35      | 18.8753          | 52.97919
231     | 19.11053         | 52.32716
1505    | 20.63933         | 48.45117