from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
msgs = [{"role": "user", "content": "What is 2+2?"}]

def render(**kw):
    try:
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, **kw
        )
    except Exception as e:
        return f"<<ERROR: {type(e).__name__}: {e}>>"

default = render()
no_think = render(enable_thinking=False)
yes_think = render(enable_thinking=True)

print("=== DEFAULT (no flag) ===")
print(repr(default))
print("\n=== enable_thinking=False ===")
print(repr(no_think))
print("\n=== enable_thinking=True ===")
print(repr(yes_think))

print("\n=== VERDICT ===")
print("flag changes output :", default != no_think or yes_think != no_think)
print("True vs False differ:", yes_think != no_think)
print("'<think>' in default:", "<think>" in default)
print("'<think>' in no_think:", "<think>" in no_think)
