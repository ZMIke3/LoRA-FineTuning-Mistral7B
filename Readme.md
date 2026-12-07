# Warframe Lore Chatbot: Finetuning Mistral-7B with LoRA

ESE 577 final project (Fall 2026). We finetune **Mistral-7B-Instruct-v0.3** to answer questions about the lore of the video game *Warframe*, using **LoRA** adapters on a **4-bit quantized** model so that training fits on a free Google Colab GPU.

## Overview

- **Data:** 302 question–answer pairs about Warframe lore, generated with Claude from the Warframe Wiki, split 70/15/15 into training (211), test (45) and validation (46) sets. The validation set is converted to multiple-choice questions (A–D).
- **Model:** Mistral-7B-Instruct-v0.3 loaded in 4-bit NF4 with `bitsandbytes`, with LoRA (r = 8, alpha = 16, dropout 0.05) on the attention projections. About 0.09% of the parameters are trained.
- **Training:** a custom PyTorch training loop (AdamW, lr 1e-4, batch size 4, 10 epochs, seed 42). The loss is computed on the answer tokens only.
- **Evaluation:**
  - *Numerical:* multiple-choice accuracy on the validation set, measured before training and after every epoch.
  - *Human:* 16 open questions asked before and after training.

## Results

| | Validation accuracy |
|---|---|
| Base model (before training) | 56.5% |
| Best during training (cosine LR schedule, epoch 2) | 71.7% |

In every experiment, validation accuracy peaked at epoch 2 while training loss kept falling, which points to overfitting. After training, the model answers in the context of the game, but many of its answers are still factually wrong. See the report for all five experiments.

## Repository structure

```
├── run.py         # baseline evaluation + training + plots
├── test.py        # loads the best adapter, runs validation and human evaluation
├── toolkit.py     # data loading, tokenization, training loop, validation, plotting
├── dataset.py     # PyTorch Dataset classes
├── train.jsonl    # training question–answer pairs
├── val.jsonl      # validation multiple-choice questions
├── test.jsonl     # held-out test pairs
└── report/        # final report (LaTeX + PDF)
```

## How to run

Run on Google Colab with a GPU runtime (T4 is enough).

1. Accept the model terms on the [Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) page and add your Hugging Face token as a Colab secret named `HF_TOKEN`.
2. Install the dependencies:
   ```
   pip install transformers peft bitsandbytes accelerate matplotlib
   ```
3. Mount Google Drive (the scripts save results to `/content/drive/MyDrive/warframe_qa/`).
4. Train:
   ```
   python run.py --epochs 10 --batch_size 4 --lr 1e-4
   ```
5. Evaluate the best saved adapter:
   ```
   python test.py
   ```

## Acknowledgments

The dataset and the multiple-choice validation set were generated with Claude (Anthropic), which was also used for discussion and debugging during the project.