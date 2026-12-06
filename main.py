from transformers import pipeline

# gen_model = pipeline("text-generation",
#                      "gpt2")
# gen_model = pipeline("text-generation",
#                      "distilbert/distilgpt2")
# gen_model = pipeline("text-generation",
#                      "Qwen/Qwen2.5-0.5B-Instruct")
gen_model = pipeline("text-generation",
                     "HuggingFaceTB/SmolLM2-360M-Instruct")




user_input = input()

result = gen_model(user_input, max_new_tokens = 50)
text = result[0]["generated_text"].strip()

print("\n" + "=" * 50)
print(text)
print("=" * 50)



