#%%
from transformers import LlavaForConditionalGeneration,LlavaProcessor
import torch

#%%
model_dir = r'/llava-learning/llava-model'
model = LlavaForConditionalGeneration.from_pretrained(model_dir,device_map='cuda',low_cpu_mem_usage=True)
processor = LlavaProcessor.from_pretrained(model_dir,patch_size=14)
#%%
from PIL import Image
import requests

prompt_text = "<image>\nWhat are these?"


messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": prompt_text},
]
prompt = processor.tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)


url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(requests.get(url, stream=True).raw)


inputs = processor(text=prompt, images=image, return_tensors="pt")

for tk in inputs.keys():
    inputs[tk] = inputs[tk].to(model.device)
generate_ids = model.generate(**inputs, max_new_tokens=20)
gen_text = processor.batch_decode(
    generate_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
)[0]

print(gen_text)
#%%
