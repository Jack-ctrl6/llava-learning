import torch
import logging
from dataclasses import dataclass, field
from transformers import LlavaForConditionalGeneration, AutoProcessor
from typing import Dict, List, Optional, Sequence, Tuple
from utils import print_trainable_parameters
from transformers import HfArgumentParser, TrainingArguments, Trainer
from data import LLavaDataset, TrainLlavaCollator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logger = logging.getLogger(__name__)
import os
os.environ['http_proxy'] = '127.0.0.1:7890'
os.environ['https_proxy'] = '127.0.0.1:7890'
@dataclass
class ModelArguements:
    model_name_or_path: Optional[str] = field(default='llava-model')
    train_type: Optional[str] = field(default='none',
                                      metadata={'help':
                                                    """
                                                    1. use_lora:使用lora训练
                                                    2. none:全量参数训练;
                                                    3. trainonly_language_model:只冻结vision_tower进行训练
                                                    4. trainonly_multi_modal_projector:只训练multi_modal_projector
                                                    5. trainonly_vision_tower:只训练vision_tower
                                                    """})


@dataclass
class DatasetArguements:
    dataset_path: Optional[str] = field(default='dataset')



def load_model_processor(model_args: ModelArguements):
    model = LlavaForConditionalGeneration.from_pretrained(model_args.model_name_or_path, device_map=device,
                                                          low_cpu_mem_usage=True,torch_dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(model_args.model_name_or_path)

    if model_args.train_type == 'none':
        logging.warning("使用全量参数进行训练")
        pass
    elif model_args.train_type == 'trainonly_language_model':
        logger.warning("trainonly_language_model")

        for param in model.vision_tower.parameters():
            param.requires_grad = False
        for param in model.multi_modal_projector.parameters():
            param.requires_grad = False

        print_trainable_parameters(model)

    elif model_args.train_type == 'trainonly_multi_modal_projector':
        logger.warning("trainonly_multi_modal_projector")

        for param in model.vision_tower.parameters():
            param.requires_grad = False
        for param in model.language_model.parameters():
            param.requires_grad = False
        print_trainable_parameters(model)

    elif model_args.train_type == 'trainonly_vision_tower':
        logger.warning("trainonly_vision_tower")

        for param in model.multi_modal_projector.parameters():
            param.requires_grad = False
        for param in model.language_model.parameters():
            param.requires_grad = False

        print_trainable_parameters(model)

    elif model_args.train_type == 'use_lora':
        from peft import LoraConfig, get_peft_model

        logger.warning("use_lora training qkvproj and multimodal_projector")
        LORA_RANK = 16
        LORA_DROPOUT = 0.05
        TARGET_MODULES = ['q_proj', 'k_proj', 'v_proj', 'o_proj']
        config = LoraConfig(
            r=LORA_RANK,
            target_modules=TARGET_MODULES,
            lora_dropout=LORA_DROPOUT,
            bias='none',
            task_type='CAUSAL_LM',
            modules_to_save=['multi_modal_projector'],  ## aims to train multi_modal_projector
        )
        model = get_peft_model(model, config)
        print_trainable_parameters(model)
    return model, processor


def load_dataset_collator(processor: AutoProcessor, dataset_args: DatasetArguements):
    llava_dataset = LLavaDataset(dataset_args.dataset_path)
    data_collator = TrainLlavaCollator(processor, IGNORE_INDEX=-100)
    return llava_dataset, data_collator


parser = HfArgumentParser((ModelArguements, DatasetArguements, TrainingArguments))
model_args, data_args, training_args = parser.parse_args_into_dataclasses(args=[
    "--model_name_or_path", "llava-model",
    "--train_type", "use_lora",
    "--dataset_path", "dataset",
    "--output_dir", "output" , # This is the required argument
    "--per_device_train_batch_size","4",
    "--num_train_epochs","30"
])

model, processor = load_model_processor(model_args)
train_dataset, data_collator = load_dataset_collator(processor, data_args)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=None,
    data_collator=data_collator,
)

trainer.train()
trainer.save_state()
trainer.save_model(output_dir=training_args.output_dir)
