from transformers import AutoModelForCausalLM, AutoTokenizer

# Download model
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
model = AutoModelForCausalLM.from_pretrained("distilgpt2")

# Save locally
tokenizer.save_pretrained("./distilgpt2_local")
model.save_pretrained("./distilgpt2_local")
