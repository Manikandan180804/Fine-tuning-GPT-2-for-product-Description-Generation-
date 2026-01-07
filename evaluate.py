"""
Evaluation script for fine-tuned GPT-2 model
"""

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import pandas as pd
from rainbow_csv import read_csv
from config import Config
import numpy as np
from rouge_score import rouge_scorer
import argparse


def evaluate_model(model_path=None, test_data_path=None):
    """Evaluate the fine-tuned model"""
    
    # Load model
    if model_path is None:
        model_path = Config.MODEL_SAVE_DIR
    
    print(f"Loading model from {model_path}...")
    model = GPT2LMHeadModel.from_pretrained(model_path)
    tokenizer = GPT2Tokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    
    # Load test data
    if test_data_path is None:
        test_data_path = Config.TEST_DATA_PATH
    
    if not pd.io.common.file_exists(test_data_path):
        print(f"Test data not found at {test_data_path}")
        print("Using sample data for evaluation")
        test_data_path = "data/sample_products.csv"
    
    test_df = read_csv(test_data_path)
    
    # Calculate perplexity
    print("\\nCalculating perplexity...")
    perplexities = []
    
    for _, row in test_df.iterrows():
        text = f"Product: {row['product_name']} | Description: {row['description']}"
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=Config.MAX_LENGTH).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss
            perplexity = torch.exp(loss)
            perplexities.append(perplexity.item())
    
    avg_perplexity = np.mean(perplexities)
    print(f"Average Perplexity: {avg_perplexity:.2f}")
    
    # Generate sample descriptions and calculate ROUGE scores
    print("\\nGenerating sample descriptions...")
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    rouge_scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}
    
    for i, row in test_df.head(5).iterrows():
        prompt = f"Product: {row['product_name']}"
        if 'category' in row and pd.notna(row['category']):
            prompt += f" | Category: {row['category']}"
        if 'features' in row and pd.notna(row['features']):
            prompt += f" | Features: {row['features']}"
        prompt += " | Description:"
        
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                inputs["input_ids"],
                max_length=200,
                temperature=Config.TEMPERATURE,
                top_k=Config.TOP_K,
                top_p=Config.TOP_P,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        reference = str(row['description'])
        
        # Extract generated description
        if "Description:" in generated_text:
            generated_desc = generated_text.split("Description:")[1].strip()
        else:
            generated_desc = generated_text
        
        # Calculate ROUGE scores
        scores = scorer.score(reference, generated_desc)
        for key in rouge_scores:
            rouge_scores[key].append(scores[key].fmeasure)
        
        print(f"\\n--- Sample {i+1} ---")
        print(f"Product: {row['product_name']}")
        print(f"Original: {reference}")
        print(f"Generated: {generated_desc}")
    
    # Print average ROUGE scores
    print("\\n=== Evaluation Results ===")
    print(f"Average Perplexity: {avg_perplexity:.2f}")
    for key in rouge_scores:
        avg_score = np.mean(rouge_scores[key])
        print(f"Average {key.upper()}: {avg_score:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned GPT-2 model")
    parser.add_argument("--model_path", type=str, default=None, help="Path to fine-tuned model")
    parser.add_argument("--test_data", type=str, default=None, help="Path to test data CSV")
    
    args = parser.parse_args()
    
    evaluate_model(args.model_path, args.test_data)


if __name__ == "__main__":
    main()
