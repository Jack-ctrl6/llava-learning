import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import LlavaForConditionalGeneration, LlavaProcessor, LlavaConfig
from transformers import CLIPProcessor, CLIPModel
import shutil

## 1. import path
clipvit_dir = Path('E:\llm-models\clip-vit-large-patch14-336')
qwen_dir = Path('E:\llm-models\Qwen2.5-0.5B-Instruct')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

## 2. load vit model and qwen model
clip_model = CLIPModel.from_pretrained(clipvit_dir, device_map=device, low_cpu_mem_usage=True)

qwen_tokenizer = AutoTokenizer.from_pretrained(qwen_dir)
qwen_model = AutoModelForCausalLM.from_pretrained(qwen_dir, device_map=device, low_cpu_mem_usage=True)

print(qwen_tokenizer.encode("<image>"), len(qwen_tokenizer), qwen_model.model.embed_tokens)  ## need to add config in qwen vocab.txt
print(qwen_model.config, clip_model.config.vision_config)

## 3. new llava config and llava model
llava_config = LlavaConfig(vision_config=clip_model.config.vision_config, text_config=qwen_model.config)
llava_model = LlavaForConditionalGeneration(llava_config)

print(llava_model.vision_tower.vision_model.embeddings,
      clip_model.vision_model.embeddings)

## 4.copy vit weight and qwen weight to new llava weight
llava_model.vision_tower.vision_model = clip_model.vision_model

print(llava_model.vision_tower.vision_model.embeddings.position_embedding.weight,
      clip_model.vision_model.embeddings.position_embedding.weight)

llava_model.language_model.model = qwen_model.model

print(llava_model.language_model.model.embed_tokens.weight.data,
      llava_model.language_model.model.embed_tokens.weight.shape)

print(qwen_model.model.embed_tokens.weight.data, qwen_model.model.embed_tokens.weight.shape)

## 4.1 copy qwen pad_id to llava_model
llava_model.config.pad_token_id = qwen_tokenizer.pad_token_id

print(llava_model.config.pad_token_id, qwen_tokenizer.pad_token_id)
## 4.2 copy qwen image_token_index to llava_model,image_token_index is special in llava not in qwen
llava_model.config.image_token_index = qwen_tokenizer.encode("<image>")[0]

## 5. save llava model and qwen tokenizer
llava_model.save_pretrained("/llava-learning/llava-model")
qwen_tokenizer.save_pretrained("/llava-learning/llava-model")
## 5.1 save clip config
autoprocessor = CLIPProcessor.from_pretrained(clipvit_dir)
autoprocessor.save_pretrained("/llava-learning/clip_model_config")
##　5.2 copy /llava-learning/clip_model_config/preprocessor_config.json to /llava-learning/llava-model
shutil.copy('/llava-learning/clip_model_config/preprocessor_config.json','/llava-learning/llava-model')