import os
import torch
import pandas as pd
from pathlib import Path
from torch.utils.data import  Dataset
from PIL import Image
from dataclasses import dataclass
from typing import Dict, List, Tuple
from transformers import LlavaForConditionalGeneration, AutoProcessor


class LLavaDataset(Dataset):
    def __init__(self, dataset_dir: str) -> None:
        super().__init__()

        self.chat_data, self.img_path = self.build_datasets(dataset_dir)

    def build_datasets(self, data_dir: str) -> Tuple[List[Dict], Path]:
        data_dir = Path(data_dir)
        img_dir = data_dir.joinpath('img')
        json_paths = data_dir.joinpath('chat.json')

        json_files = pd.read_json(json_paths).to_dict(orient="records")
        return json_files, img_dir

    def __len__(self) -> int:
        return len(self.chat_data)

    def __getitem__(self, idx: int) -> Tuple[str, str, Path]:
        cur_data = self.chat_data[idx]
        conversation = cur_data["conversations"]
        human_input = conversation[0]["value"]
        bot_output = conversation[1]["value"]

        image_path = self.img_path.joinpath(cur_data["image"])
        return human_input, bot_output, image_path


@dataclass
class QaImageOutput:
    q_input_ids: torch.Tensor
    pixel_values: torch.Tensor
    a_input_ids: torch.Tensor


def build_qaimage(processor: AutoProcessor, q_text: str, a_text: str, image_path: str) -> QaImageOutput:
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": q_text}
    ]
    prompt = processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    image = Image.open(image_path)
    inputs = processor(prompt, image, return_tensors='pt')

    a_inputs_ids = processor.tokenizer(a_text, return_tensors='pt', padding="longest", truncation=True)['input_ids']
    res = QaImageOutput(
        q_input_ids=inputs.get('input_ids'),
        pixel_values=inputs.get('pixel_values'),
        a_input_ids=a_inputs_ids,
    )
    return res


class TrainLlavaCollator:
    def __init__(self, processor: AutoProcessor, IGNORE_INDEX: int) -> None:
        self.processor = processor
        self.IGNORE_INDEX = IGNORE_INDEX

    def convert_one_piece(self, q_input_ids: torch.Tensor, a_input_ids: torch.Tensor):
        input_ids = torch.concat(
            [
                q_input_ids,
                a_input_ids,
                torch.tensor(self.processor.tokenizer.eos_token_id).reshape(1, -1)
            ], axis=1)
        labels = torch.concat(
            [
                torch.full(q_input_ids.shape, self.IGNORE_INDEX),
                a_input_ids,
                torch.tensor(self.processor.tokenizer.eos_token_id).reshape(1, -1)
            ], axis=1)
        return input_ids, labels

    def __call__(self, features: List[Tuple[str, str, str]]) -> Dict[
        str, torch.Tensor]:  # q_text:str,a_text:str,image_path:str
        input_ids_list = []
        labels_list = []
        pixel_values = []
        max_input_len_list = []

        for feature in features:
            qaimage_output = build_qaimage(self.processor, feature[0], feature[1], feature[2])
            temp_input_ids, temp_labels = self.convert_one_piece(qaimage_output.q_input_ids, qaimage_output.a_input_ids)
            max_input_len_list.append(temp_input_ids.shape[1])
            input_ids_list.append(temp_input_ids)
            labels_list.append(temp_labels)
            pixel_values.append(qaimage_output.pixel_values)

        max_input_len = max(max_input_len_list)

        final_input_ids = torch.concat([
            torch.concat([
                torch.full((1, max_input_len - max_input_len_list[index]), self.processor.tokenizer.pad_token_id), value
            ], axis=1) for index, value in enumerate(input_ids_list)
        ])
        final_labels = torch.concat([
            torch.concat([
                torch.full((1, max_input_len - max_input_len_list[index]), self.IGNORE_INDEX), value
            ], axis=1) for index, value in enumerate(labels_list)
        ])
        final_pixel_values = torch.concat(pixel_values, axis=0)
        attention_mask = torch.ones_like(final_input_ids)
        attention_mask[final_input_ids == self.processor.tokenizer.pad_token_id] = 0

        return {
            "input_ids": final_input_ids,
            "attention_mask": attention_mask,
            "labels": final_labels,
            "pixel_values": final_pixel_values,
        }

if __name__ == '__main__':
    img_dir = Path("dataset/img")
    json_dir = Path("dataset/chat.json")
    llama_dir = Path("llava-model")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_paths = list(img_dir.glob("*.jpg"))
    json_files = pd.read_json(json_dir).to_dict(orient="records")

    print(len(img_paths))

    llava_processor = AutoProcessor.from_pretrained(llama_dir)
    llava_model = LlavaForConditionalGeneration.from_pretrained(llama_dir, device_map=device, low_cpu_mem_usage=True)

    llavadataset = LLavaDataset('dataset')
    print(len(llavadataset))
    print(llavadataset[100])

    tlmc = TrainLlavaCollator(llava_processor, IGNORE_INDEX=-100)
    d = tlmc([llavadataset[0],llavadataset[1]])
    print(d)
