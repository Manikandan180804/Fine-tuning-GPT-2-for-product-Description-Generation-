# Fine-tuning GPT-2 for Product Description Generation

A complete project for fine-tuning GPT-2 language model to generate high-quality product descriptions. This system learns from product names, categories, and features to create engaging, marketing-ready descriptions.

## 🎯 Project Overview

This project demonstrates how to:
- Fine-tune GPT-2 on custom product description data
- Generate multiple description variations for products
- Evaluate generated descriptions for quality and relevance
- Deploy a trained model for inference

## 📋 Requirements

- Python 3.8+
- PyTorch 2.0+
- Transformers (Hugging Face)
- CUDA-capable GPU (recommended but not required)

## 🚀 Installation

1. **Clone or download this repository**

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Download NLTK data (for evaluation):**
```python
python -c "import nltk; nltk.download('punkt')"
```

## 📊 Data Preparation

### Data Format

Your training data should be a CSV file with the following columns:
- `product_name` (required): Name of the product
- `description` (required): Product description
- `category` (optional): Product category
- `features` (optional): Key product features

### Sample Data

A sample dataset is provided in `data/sample_products.csv`. You can use this as a template for your own data.

### Creating Your Dataset

1. Prepare your data in CSV format
2. Place training data in `data/train.csv`
3. Optionally create `data/val.csv` for validation
4. Optionally create `data/test.csv` for testing

Or use the included data preprocessing utilities to split a single dataset:

```python
from data_preprocessing import ProductDescriptionDataset, prepare_datasets

# Load and split your data
prepare_datasets('data/sample_products.csv', train_ratio=0.8, val_ratio=0.1)
```

## 🔧 Configuration

Edit `config.py` to customize training parameters:

```python
# Model selection
MODEL_NAME = "gpt2"  # Options: gpt2, gpt2-medium, gpt2-large, gpt2-xl

# Training parameters
BATCH_SIZE = 8
LEARNING_RATE = 5e-5
NUM_EPOCHS = 3

# Generation parameters
TEMPERATURE = 0.7
TOP_K = 50
TOP_P = 0.95
```

## 🎓 Training

### Basic Training

```bash
python train.py
```

### Training with Custom Parameters

Edit `config.py` before running, or modify the training script to accept command-line arguments.

The trained model will be saved to `models/gpt2-product-description/` by default.

### Training Progress

- Checkpoints are saved every 500 steps
- Training logs are saved to `logs/`
- Use TensorBoard to visualize training:
```bash
tensorboard --logdir=logs
```

## 🎨 Generating Descriptions

### Command Line Interface

Generate descriptions for a single product:

```bash
python generate.py --product_name "Wireless Mouse" \
                   --category "Electronics" \
                   --features "Ergonomic, Rechargeable, Silent clicks" \
                   --num_sequences 3
```

### Python API

```python
from generate import load_model, generate_description

# Load the fine-tuned model
model, tokenizer, device = load_model("models/gpt2-product-description")

# Generate descriptions
descriptions = generate_description(
    model, tokenizer, device,
    product_name="Wireless Mouse",
    category="Electronics",
    features="Ergonomic, Rechargeable, Silent clicks",
    num_return_sequences=3
)

for i, desc in enumerate(descriptions, 1):
    print(f"Description {i}: {desc}")
```

## 📈 Evaluation

Evaluate your model's performance:

```bash
python evaluate.py --model_path models/gpt2-product-description
```

This will compute:
- Perplexity on test set
- ROUGE scores
- Sample generated descriptions

## 📁 Project Structure

```
Fine-tuning-GPT-2-for-product-Description-Generation/
│
├── config.py                 # Configuration parameters
├── train.py                  # Training script
├── generate.py               # Inference script
├── evaluate.py               # Evaluation script
├── data_preprocessing.py     # Data processing utilities
├── requirements.txt          # Python dependencies
│
├── data/                     # Dataset directory
│   ├── sample_products.csv   # Sample dataset
│   ├── train.csv            # Training data (you create this)
│   ├── val.csv              # Validation data (optional)
│   └── test.csv             # Test data (optional)
│
├── models/                   # Saved models directory
│   └── gpt2-product-description/
│
├── checkpoints/              # Training checkpoints
├── logs/                     # Training logs
└── output/                   # Generated outputs
```

## 🔍 Example Usage

### Example 1: Basic Product

```bash
python generate.py --product_name "Coffee Mug"
```

Output:
```
Description 1: A stylish and durable coffee mug perfect for your morning brew...
Description 2: Enjoy your favorite beverages in this ceramic coffee mug...
Description 3: This premium coffee mug combines functionality with elegant design...
```

### Example 2: Product with Details

```bash
python generate.py \
    --product_name "Running Shoes" \
    --category "Footwear" \
    --features "Breathable mesh, Cushioned sole, Lightweight"
```

## 🎯 Tips for Best Results

1. **Quality Data**: Use 500+ high-quality product descriptions for training
2. **Consistent Format**: Keep your description style consistent across the dataset
3. **Diverse Examples**: Include various product categories for better generalization
4. **Fine-tuning Duration**: 3-5 epochs typically work well; avoid overfitting
5. **Temperature**: Lower (0.5-0.7) for focused descriptions, higher (0.8-1.0) for creative ones

## 🛠️ Troubleshooting

### Out of Memory Error
- Reduce `BATCH_SIZE` in `config.py`
- Use `gpt2` instead of larger models
- Enable gradient accumulation

### Poor Quality Generations
- Increase training epochs
- Use more training data
- Adjust generation parameters (temperature, top_p, top_k)

### Slow Training
- Use a GPU if available
- Enable mixed precision training (FP16)
- Reduce sequence length

## 📚 Additional Resources

- [GPT-2 Paper](https://openai.com/blog/better-language-models/)
- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers/)
- [GPT-2 Model Cards](https://huggingface.co/gpt2)

## 📄 License

This project is open source and available for educational and commercial use.

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Add new features
- Improve documentation
- Report bugs
- Suggest enhancements

## 📧 Contact

For questions or feedback, please open an issue in the repository.

---

**Happy Generating! 🚀**
