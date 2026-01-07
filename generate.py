"""
Inference script for generating product descriptions using fine-tuned GPT-2
"""

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from config import Config
import argparse


def load_model(model_path=None):
    """Load the fine-tuned model and tokenizer"""
    if model_path is None:
        model_path = Config.MODEL_SAVE_DIR
    
    print(f"Loading model from {model_path}...")
    model = GPT2LMHeadModel.from_pretrained(model_path)
    tokenizer = GPT2Tokenizer.from_pretrained(model_path)
    
    # Set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    
    return model, tokenizer, device


def generate_description(model, tokenizer, device, product_name, category=None, features=None, num_return_sequences=3):
    """Generate product description"""
    # Format input prompt
    prompt = f"<|startoftext|>Product: {product_name}\n"
    if category:
        prompt += f"Category: {category}\n"
    if features:
        prompt += f"Features: {features}\n"
    prompt += "Description: "
    
    # Tokenize
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_length=Config.MAX_LENGTH,
            temperature=Config.TEMPERATURE,
            top_k=Config.TOP_K,
            top_p=Config.TOP_P,
            num_return_sequences=num_return_sequences,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Decode and extract descriptions
    descriptions = []
    for output in outputs:
        text = tokenizer.decode(output, skip_special_tokens=True)
        # Extract just the description part
        if "Description: " in text:
            description = text.split("Description: ")[1].strip()
            descriptions.append(description)
        else:
            descriptions.append(text)
    
    return descriptions


def main():
    parser = argparse.ArgumentParser(description="Generate product descriptions")
    parser.add_argument("--product_name", type=str, required=True, help="Product name")
    parser.add_argument("--category", type=str, default=None, help="Product category")
    parser.add_argument("--features", type=str, default=None, help="Product features")
    parser.add_argument("--model_path", type=str, default=None, help="Path to fine-tuned model")
    parser.add_argument("--num_sequences", type=int, default=3, help="Number of descriptions to generate")
    
    args = parser.parse_args()
    
    # Load model
    model, tokenizer, device = load_model(args.model_path)
    
    # Generate descriptions
    descriptions = generate_description(
        model, tokenizer, device,
        args.product_name,
        args.category,
        args.features,
        args.num_sequences
    )
    
    # Print results
    print(f"\n{'='*60}")
    print(f"Product: {args.product_name}")
    if args.category:
        print(f"Category: {args.category}")
    if args.features:
        print(f"Features: {args.features}")
    print(f"{'='*60}\n")
    
    for i,  desc in enumerate(descriptions, 1):
        print(f"Description {i}:")
        print(desc)
        print()


if __name__ == "__main__":
    main()
