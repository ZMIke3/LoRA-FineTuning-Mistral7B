import json
import random
import math
import torch
import matplotlib.pyplot as plt
from typing import List
from dataset import training_dataset, mcq_test_val_dataset
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup



def save_to_jsonl(name: str, data):
    with open(name, "w", encoding="utf-8") as file:
        for d in data:
            file.write(json.dumps(d) + "\n")

def train_test_val_split(datafile, key, shuffle: bool, train: float, test: float, val: float):

    assert math.isclose(train + test + val, 1), "(train + test + val) must == 1"

    with open(datafile, "r", encoding="utf-8") as file:
        data = json.load(file)

    data_size = len(data[key])

    if shuffle:
        random.shuffle(data[key])

    train_end = math.floor(data_size * train)
    test_end = train_end + math.floor(data_size * test)

    train_data = data[key][:train_end]
    test_data = data[key][train_end:test_end]
    val_data = data[key][test_end:]


    save_to_jsonl("train.jsonl", train_data)
    save_to_jsonl("test.jsonl", test_data)
    save_to_jsonl("val.jsonl", val_data)

    return train_data, test_data, val_data

def get_dataset(datafile):

    data = []
    with open(datafile, "r", encoding="utf-8") as file:
        for line in file:
            data.append(json.loads(line))

    return data

def get_prompt_lens(qa_pairs, tokenizer):
    prompt_lens = []
    for pair in qa_pairs:
        prompt_text = tokenizer.apply_chat_template([pair[0]], tokenize=True, add_generation_prompt=True, return_dict=True)
        prompt_lens.append(len(prompt_text["input_ids"]))
    return prompt_lens

def get_labels(tokenized_text, prompt_lens):
    labels = []
    for i in range(len(tokenized_text["input_ids"])):
        text = tokenized_text["input_ids"][i]
        n = prompt_lens[i]
        label = [-100] * n + text[n:]
        labels.append(label)
    return labels

def format_mcq(item):
    options = "\n".join(f"{k}. {v}" for k, v in item["options"].items())
    return (f"{item['question']}\n\n" f"{options}\n\n" "Answer with the letter of the correct option.")

def train_dataset(datafile, tokenizer):

    data = get_dataset(datafile)

    pairs = [[{"role": "user", "content": qa["question"]}, {"role": "assistant", "content": qa["answer"]},] for qa in data]

    prompt_lens = get_prompt_lens(pairs, tokenizer)

    tokenized_text = tokenizer.apply_chat_template(pairs, tokenize=True, add_generation_prompt=False, return_dict=True)

    labels = get_labels(tokenized_text, prompt_lens)

    return tokenized_text["input_ids"], labels, tokenized_text["attention_mask"]

def test_val_dataset(datafile, tokenizer):
    data = get_dataset(datafile)

    pairs = [[{"role": "user", "content": format_mcq(qa)},] for qa in data] 

    answers = [qa["answer"] for qa in data]

    tokenized_text = tokenizer.apply_chat_template(pairs, tokenize=True, add_generation_prompt=True, return_dict=True)
    
    return tokenized_text["input_ids"], tokenized_text["attention_mask"], answers

def get_train_dataloader(datafile, tokenizer, batch_size, shuffle):
    inputs, labels, attn_mask = train_dataset(datafile, tokenizer)

    dataset = training_dataset(inputs, labels, attn_mask)
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
        print("tokenizer.pad_token_id is None. Using tokenizer.eos_token")

    def collate_fn(batch):
        batch_inputs = [item["inputs"] for item in batch]
        batch_labels = [item["labels"] for item in batch]
        batch_attn_mask = [item["attn_mask"] for item in batch]

        return {
            "inputs": pad_sequence(batch_inputs, batch_first=True, padding_value=pad_token_id),
            "labels": pad_sequence(batch_labels, batch_first=True, padding_value=-100),
            "attn_mask": pad_sequence(batch_attn_mask, batch_first=True, padding_value=0),
        }

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)

def get_test_val_dataloader(datafile, tokenizer, batch_size, shuffle):
    inputs, attn_mask, answers = test_val_dataset(datafile, tokenizer)

    dataset = mcq_test_val_dataset(inputs, attn_mask, answers)

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
        print("tokenizer.pad_token_id is None. Using tokenizer.eos_token")

    def collate_fn(batch):
        batch_inputs = [item["inputs"] for item in batch]
        batch_attn_mask = [item["attn_mask"] for item in batch]
        batch_answers = [item["answers"] for item in batch]


        return {
            "inputs": pad_sequence(batch_inputs, batch_first=True, padding_value=pad_token_id),
            "answers": batch_answers,
            "attn_mask": pad_sequence(batch_attn_mask, batch_first=True, padding_value=0),
        }

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)

def validate(model, valloader, device, epoch):
    model.eval()

    letter_ids = [1098, 1133, 1102, 1152] # ▁A ▁B ▁C ▁D for the Mistral v0.3 Instruct v0.3
    letters = ["A", "B", "C", "D"]

    num_correct = 0
    total = 0

    with torch.no_grad():
        for batch in valloader:
            inputs = batch["inputs"].to(device)
            attn_mask = batch["attn_mask"].to(device)

            logits = model(input_ids=inputs, attention_mask=attn_mask).logits
            pred = letters[logits[0, -1, letter_ids].argmax().item()]
            num_correct += int(pred == batch["answers"][0])
            total += 1
        
        print (f"Epoch:{epoch} Val Accuracy: {num_correct / total}")
        model.train()
        return num_correct / total

def train(model, train_datafile, valloader, epochs, optim, tokenizer, batch_size, shuffle):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    dataloader = get_train_dataloader(train_datafile, tokenizer, batch_size, shuffle)

    training_steps = len(dataloader) * epochs
    warmup_steps = int(0.1 * training_steps)

    scheduler = get_cosine_schedule_with_warmup(optimizer=optim, num_warmup_steps=warmup_steps, num_training_steps=training_steps)

    model.train()
    model.config.use_cache = False

    train_loss = []
    val_accuracy = []
    best_accuracy = float('-inf')

    for epoch in range(epochs):

        epoch_loss = 0

        for batch in dataloader:

            inputs = batch["inputs"].to(device)
            labels = batch["labels"].to(device)
            attn_mask = batch["attn_mask"].to(device)

            preds = model(input_ids=inputs, attention_mask=attn_mask, labels=labels)

            loss = preds.loss

            loss.backward()

            optim.step()
            scheduler.step()

            optim.zero_grad()

            epoch_loss += loss.item()

        train_loss.append(epoch_loss / len(dataloader))

        print (f"Epoch: {epoch+1} Avg Loss: {epoch_loss / len(dataloader)}")

        accuracy = validate(model, valloader, device, epoch+1)
        val_accuracy.append(accuracy)

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            model.save_pretrained("/content/drive/MyDrive/warframe_qa/best_adapter")

    return train_loss, val_accuracy

def query_model(model, tokenizer, prompt, max_new_tokens=256):
    model.eval()
    model.config.use_cache = True
    _query = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)

    with torch.no_grad():
        pred = model.generate(**_query, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.1, pad_token_id=tokenizer.eos_token_id)

    return tokenizer.decode(pred[0, _query["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def plot_training_curves(train_loss, val_acc, savepath="curves.png"):
 
    epochs = len(train_loss)
    assert len(val_acc) == epochs + 1, (f"Expected val_acc to have {epochs + 1} entries (baseline + per-epoch), "f"got {len(val_acc)}")

    loss_epochs = list(range(1, epochs + 1))
    acc_epochs = list(range(0, epochs + 1))   # epoch 0 = pre-training baseline

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax_loss.plot(loss_epochs, train_loss, marker="o", color="tab:blue")
    ax_loss.set_title("Training Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_xticks(acc_epochs)
    ax_loss.set_xlim(-0.5, epochs + 0.5)
    ax_loss.grid(alpha=0.3)

    ax_acc.plot(acc_epochs, val_acc, marker="o", color="tab:orange", label="Val accuracy")
    ax_acc.scatter([0], [val_acc[0]], s=120, color="tab:red", zorder=3, label=f"Baseline (pre-train): {val_acc[0]:.3f}")
    ax_acc.axhline(val_acc[0], color="tab:red", linestyle="--", alpha=0.4)
    ax_acc.set_title("Validation Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_xticks(acc_epochs)
    ax_acc.set_xlim(-0.5, epochs + 0.5)
    ax_acc.grid(alpha=0.3)
    ax_acc.legend()

    fig.tight_layout()
    fig.savefig(savepath, dpi=150)
    plt.close(fig)
    print(f"Saved plot to {savepath}")
