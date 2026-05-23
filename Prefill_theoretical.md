**Step 1: Attention projections (per layer, per token)**
4 linear maps. Note the dimensions carefully because of the GQA decoupling:
* Q projection: 2560 -> `n_q . h_d` = 4096. Cost: `2 . 2560 . 4096`
* K projection: 2560 -> `n_kv . h_d` = 8 x 128 = 1024. Cost: `2 . 2560 . 1024`
* V projection: 2560 -> `n_kv . h_d` = 8 x 128 = 1024. Cost: `2 . 2560 . 1024`
* Output projection: takes the attention output `n_q . h_d` = 4096 back to 2560. Cost: `2 . 4096 . 2560`

Summing the four:
```
QKV + O = 2 . 2560 . (4096 + 1024 + 1024 + 4096)
        = 2 . 2560 . 10240
        = 52,428,800 FLOPs/token
```

**Step 2: The attention score + value computation (per layer)**
This is the part that is not linear in `S` - it's the `S x S` interaction. Two batched matmuls across all heads:
* Scores `QK^T`: for each query token, dot its Q against every K. 
    Per query token, across all 32 query heads: `2 . n_q . h_d . S` = `2 . 4096 . S` 
* Weighted sum `(softmax).V`: same shape. Another `2 . 4096 . S`.

So per token `4 . 4096 . S = 16384.S` FLOPs. 
Over a prompt of `S` tokens this becomes `16384.S^2` per layer - the quadratic term. 

**Step 3: The MLP / SwiGLU block (per layer, per token)**
`hidden_act` is `silu` and Qwen3 uses a gated MLP (SwiGLU), which means 3 weight matrices, not 2:
* gate projection: 2560 -> 9728. Cost: `2 . 2560 . 9728`
* up projection:   2560 -> 9728. Cost: `2 . 2560 . 9728`
* down projection: 9728 -> 2560. Cost: `2 . 9728 . 2560`

`MLP = 2 . 2560 . 9728 . 3 = 149,422,080 FLOPs/token`


**Step 4: Per-layer Total**
per_layer = QKV+O   +   attention(S^2)  +   MLP
          = 52,428,800 + 16384.S + 149,422,080    (per token; the 16384.S is the S-dependent part)
          = 201,850,880 + 16384.S


**Step 5: All 36 layers**
all_layers = 36 . (201,850,880 + 16384.S)
           = 7,266,631,680 + 589,824.S FLOPs/token


**Step6: The LM head (once, not per layer)**
The final projection maps the hidden state to vocab logits: 2560 -> 151936.
`LM head = 2 . 2560 . 151936 = 777,912,320 FLOPs/token`

`tie_word_embeddings = true` only means the embedding matrix and this output matrix share the same weights - it saves memory, not compute. The matmul still happens. 
The input embedding lookup itself is a gather, ~0 FLOPs


**Step 7: Total per token, then total prefill**
`per_token = 7,266,631,680 + 777,912,320 + 589,824.S = 8,044,544,000 + 589,824.S FLOPs/token`

Total prefill over `S` tokens - multiply  by `S`:

`Prefill FLOPs = 8.044 x 10^9 . S  +  589,824 . S^2`





The dense rule is `FLOPs ~ 2 . N_params . tokens`. Non-embedding parameter count for the model is ~ 4.02B. 
`2 . 4.02e9 = 8.04e9` - matches the linear coefficient above almost exactly


In the compute-bound regime, TTFT is just prefill FLOPs divided by peak throughput. 

**The model:**
TTFT (cold start, empty cache) ~ total prefill FLOPs / (peak FLOP/s)

Peak = 8.8 TFLOP/s = `8.8e12` FLOP/s

TTFT = (8.0445 x 10^9 . S  + 589,824 . S^2) / 8.8 x 10^12

S    |  Numerator (Total FLOPs) | TTFT (theoretical) 
15   | 1.208e11                 | 13.7 ms             
35   | 2.823e11                 | 32.1 ms            
231  | 1.890e12                 | 215 ms             
1505 | 1.344e13                 | 1530 ms            



___
Percentage of peak FLOPs achieved
S    |  Prefill (Total FLOPs)   | Measured TTFT (s) | Effective TFLOP/s | % of 8.8 TFLOP/s peak
15   | 1.208e11                 | 0.1327            | 0.910             | 10.3%
35   | 2.823e11                 | 0.2023            | 1.396             | 15.9%
231  | 1.890e12                 | 0.6389            | 2.958             | 33.6%
1505 | 1.344e13                 | 3.631             | 3.702             | 42.1%

The dominant effect at small `S` is fixed per-prefill overhead that doesn't scale with token count 
___