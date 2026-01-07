import os
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from datasets import Dataset
import pandas as pd
from config import Config

def main():
    print("Starting GPT-2 Fine-tuning for Product Descriptions...")
    tokenizer = GPT2Tokenizer.from_pretrained(Config.MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(Config.MODEL_NAME)
    if not os.path.exists(Config.TRAIN_DATA_PATH):
        print(f"Training data not found. Using sample data...")
        train_df = pd.read_csv("data/sample_products.csv")
    else:
        train_df = pd.read_csv(Config.TRAIN_DATA_PATH)
    def format_text(row):
        text = f"Product: {row['product_name']}"
        if 'category' in row and pd.notna(row['category']):
            text += f" | Category: {row['category']}"
        if 'features' in row and pd.notna(row['features']):
            text += f" | Features: {row['features']}"
        text += f" | Description: {row['description']}"
        return text
    train_df['text'] = train_df.apply(format_text, axis=1)
    train_dataset = Dataset.from_pandas(train_df[['text']])
    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=Config.MAX_LENGTH)
    tokenized_dataset = train_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    training_args = TrainingArguments(
        output_dir=Config.OUTPUT_DIR,
        num_train_epochs=Config.NUM_EPOCHS,
        per_device_train_batch_size=Config.BATCH_SIZE,
        learning_rate=Config.LEARNING_RATE,
        warmup_steps=Config.WARMUP_STEPS,
        weight_decay=Config.WEIGHT_DECAY,
        logging_dir=Config.LOG_DIR,
        logging_steps=Config.LOGGING_STEPS,
        save_steps=Config.SAVE_STEPS,
        fp16=Config.USE_FP16 and torch.cuda.is_available(),
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=tokenized_dataset,
    )
    print("Training model...")
    trainer.train()
    print(f"Saving model to {Config.MODEL_SAVE_DIR}...")
    model.save_pretrained(Config.MODEL_SAVE_DIR)
    tokenizer.save_pretrained(Config.MODEL_SAVE_DIR)
    print("Training complete!")

if __name__ == "__main__":
    main()
