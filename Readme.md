## **Introduction**

This project demonstrates how to combine **large language models (LLMs, e.g., Qwen, LLaMA)** with **vision encoders (e.g., ViT)** to build a **Vision-Language Model (VLM)** similar to LLaVA.

Key learning objectives include:

* **Dataset preparation**: Constructing aligned vision-language datasets for VLM training.
* **Model architecture**: Integrating a pretrained LLM (e.g., Qwen) with a vision backbone (e.g., ViT) using a projector module.
* **Training strategies**:
  * **Full fine-tuning**: Updating all parameters of the model.
  * **Parameter-efficient fine-tuning (PEFT)**: Leveraging techniques like **LoRA (Low-Rank Adaptation)** for compute-efficient adaptation.
  * **Partial fine-tuning**: Freezing the vision encoder or LLM while tuning specific components.

Notably, the entire training process is optimized for **resource efficiency**. For example, the model can be trained on a single **NVIDIA GTX 4060 Ti (16GB)** GPU in just **3 days**, achieving competitive performance despite limited hardware.

## Model

Use this model to build new vlm.

* llm---------Qwen2.5-0.5B-Instruct------------output hidden state shape 【bs seqlen dims】 dims=1024
* vision------clip-vit-large-patch14-336-------output image last hidden state shape 【bs len dims】 dims=1024

they can be download in huggingface.

## Architecture

* combine
  * combine.py
  * test-llava.py
* data
  * process-data.ipynb
* dataset
  * img
  * chat.json
* model-test
* model
  * qwen-model
  * vision-model
* train.py
* infer.ipynb
* utils.py
* data.py

download the two models into `model/qwen-model` files and `model/vision-model` files respectly from huggingfaces.

**Then according to this infomations to modify qwen configation**

1. In the `tokenizer_config.json` file, add the following entry to the `added_tokens_decoder` section:

```
"151646": {
  "content": "<image>",
  "lstrip": false,
  "normalized": false,
  "rstrip": false,
  "single_word": false,
  "special": true
}
```

2. Additionally, include `"<image>"` in the `additional_special_tokens` list in the same file.

## Dataset and Data

The dataset in the `dataset` files,include `img` files and `chat.json`,`img` files incluede images and `chat.json` file include chat data.

The Data process methods is on the `data/process-data.ipynb` files.It includes `LlavaDataset,build_qaimage,TrainLlavaCollator`.

## Run

Though this project contains many files, **the most critical components are all included in five files**.

**First, it is necessary to run `combine/combine.py` to obtain the new LLaVA model, whose weights are randomly initialized.Then you can use `combine/test-llava.ipynb`to test the new llava,though its MultiModalProjector weight is randomly initial.**
