from mlx_lm import load

MODEL_ID = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
_, tokenizer = load(MODEL_ID)

dummy = "x"
full = tokenizer.apply_chat_template([{"role": "user", "content": dummy}], add_generation_prompt=True)
dummy_tokens = tokenizer.encode(dummy)
overhead = len(full) - len(dummy_tokens)
print(f"Template overhead: {overhead} tokens")