import os, sys, torch, transformers
import bitsandbytes
from typing import List
from transformers import BitsAndBytesConfig, AutoTokenizer, AutoModelForCausalLM, set_seed
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.optim import AdamW
import torch.nn as nn
from toolkit import get_dataset, get_train_dataloader, train, query_model, save_to_jsonl, validate, get_test_val_dataloader, plot_training_curves
import argparse

# ----- Setup ----- #
set_seed(42)

model_id = "mistralai/Mistral-7B-Instruct-v0.3"
tokenizer = AutoTokenizer.from_pretrained(model_id)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
)


# ---- Fine Tuning ---- #

lora_config = LoraConfig(
    r=8, 
    lora_alpha=16, 
    lora_dropout=0.05, 
    target_modules=["q_proj","k_proj","v_proj","o_proj"], 
    task_type="CAUSAL_LM"
)

model = prepare_model_for_kbit_training(model)

model = get_peft_model(model, lora_config)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_set",  default="train.jsonl")
    parser.add_argument("--val_set",  default="val.jsonl")
    parser.add_argument("--batch_size", type=int, default="4")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)

    args = parser.parse_args()
    print("Training for", args.epochs, "epochs", "with lr", args.lr)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    optim = AdamW((param for param in model.parameters() if param.requires_grad), lr=args.lr)

    model.print_trainable_parameters()

    # --- Model Initial Test --- #

    prompts = [
        "Who is the Lotus in Warframe?",
        "What is the Second Dream Quest in Warframe?",
        "Who are the Tenno in Warframe?",
        "Who are the Sentients in Warframe?",
        "Who are the members of the Hex in Warframe?",
        "Who is Albrecht Entrati in Warframe?",
        "What is the Duviri Paradox in Warframe?",
        "What is Höllvania in Warframe?",
    ]

    held_out_prompts = [
        "Who is Vala Glarios and how is Vala Glarios connected to Parvos Granum?",         
        "What is the Worm Queen like?",                                                    
        "What was Kahl-175's plan to stop the Sentient Condrix?",                  
        "Why did Captain Xeto let the Stalker escape?",                            
        "What did Principal Investigator Kaleen find aboard the Zariman Ten Zero?",
        "Who was the unnamed stranger who visited Duviri before Teshin?",          
        "What happened to the rainbow eels of Lake Verula in Duviri?",             
        "What secrets did Excalibur Umbra's memories hold?",                       
    ]

    results = [{"question": prompt, "answer": query_model(model, tokenizer, prompt)} for prompt in prompts]
    
    _results = [{"question": prompt, "answer": query_model(model, tokenizer, prompt)} for prompt in held_out_prompts]
    
    save_to_jsonl("/content/drive/MyDrive/warframe_qa/human_eval_pretrain_not_held_out.jsonl", results)

    save_to_jsonl("/content/drive/MyDrive/warframe_qa/human_eval_pretrain_held_out.jsonl", _results)

    valloader = get_test_val_dataloader(args.val_set, tokenizer, 1, False)

    val_acc = [validate(model, valloader, device, 0)]

    save_to_jsonl("/content/drive/MyDrive/warframe_qa/val_acc_pretrain.jsonl", val_acc)


    # --- Model Training --- #

    train_loss, val_accuracy = train(model, args.train_set, valloader, args.epochs, optim, tokenizer, args.batch_size, True)

    val_acc.extend(val_accuracy)

    save_to_jsonl("/content/drive/MyDrive/warframe_qa/val_acc_posttrain.jsonl", val_acc)

    save_to_jsonl("/content/drive/MyDrive/warframe_qa/train_loss_posttrain.jsonl", train_loss)

    plot_training_curves(train_loss, val_acc, "/content/drive/MyDrive/warframe_qa/plots.png")


if __name__ == "__main__":
    main()
