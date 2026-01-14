from unsloth import FastLanguageModel
import torch
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset


max_seq_length = 2048
dtype = None
load_in_4bit = True

# Load the basic model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/llama-3-8b-bnb-4bit",
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)

# LoRA (Low-Rank Adaptation)
model = FastLanguageModel.get_peft_model(
    model,
    r = 16, # rank (16 is very small)
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth", 
    random_state = 42,
)


# Data 
gsm8k_prompt = """### Question:
{}

### Answer:
{}"""

EOS_TOKEN = tokenizer.eos_token # When to stop

def formatting_func(examples):
    questions = examples["question"]
    answers   = examples["answer"]
    texts = []
    for q, a in zip(questions, answers):
        # pairing question and answer
        text = gsm8k_prompt.format(q, a) + EOS_TOKEN
        texts.append(text)
    return { "text" : texts, }

# load and map data
dataset = load_dataset("gsm8k", "main", split = "train")
dataset = dataset.map(formatting_func, batched = True)



# Test question
test_q = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether?"


# some code that AI wanted here (prepare inference)
FastLanguageModel.for_inference(model) 
inputs = tokenizer([gsm8k_prompt.format(test_q, "")], return_tensors = "pt").to("cuda")


print("\n--- TEST BEFORE ---")
# Generate answer before fine tuning
outputs_before = model.generate(**inputs, max_new_tokens = 64, use_cache = True)
print(tokenizer.batch_decode(outputs_before)[0])

# --- TRAIN ---
print("\n...begin fine-tuning...")

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    dataset_num_proc = 2,
    packing = False,
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        max_steps = 60, # short for text
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 1,
        optim = "adamw_8bit",
        output_dir = "outputs",
    ),
)

trainer.train()

# --- NEW TEST ---
print("\n--- TEST AFTER ---")
FastLanguageModel.for_inference(model)
outputs_after = model.generate(**inputs, max_new_tokens = 64, use_cache = True)
print(tokenizer.batch_decode(outputs_after)[0])