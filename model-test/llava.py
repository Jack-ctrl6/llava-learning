from pathlib import Path
from transformers import LlavaForConditionalGeneration,AutoProcessor,LlavaProcessor
import torch


llava_dir = Path('llava-1.5-7b-hf')

print(llava_dir)

model = LlavaForConditionalGeneration.from_pretrained(llava_dir,device_map='cuda',torch_dtype=torch.bfloat16,low_cpu_mem_usage=True)
processor = LlavaProcessor.from_pretrained(llava_dir)
print(model.config)

from PIL import Image
import requests


prompt = "USER: <image>\nWhat's the content of the image? ASSISTANT:"
url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(requests.get(url, stream=True).raw)

inputs = processor(images=image, text=prompt, return_tensors="pt")

for kk in inputs.keys():
    inputs[kk] = inputs[kk].to('cuda')


output = model.generate(**inputs, max_new_tokens=15)
# processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
print(processor.decode(output[0][2:], skip_special_tokens=True))