# Quick Start Guide

## Install Dependencies
```bash
pip install -r requirements.txt
```

## Option 1: Use Sample Data (Quickest)
```bash
# Train with included sample data
python train.py

# Generate descriptions
python generate.py --product_name "Smart Watch" --category "Wearables"
```

## Option 2: Use Your Own Data
1. Create `data/train.csv` with columns: `product_name`, `description`, `category` (optional), `features` (optional)
2. Run training:
```bash
python train.py
```
3. Generate descriptions:
```bash
python generate.py --product_name "Your Product" --features "Your Features"
```

## Explore Interactively
```bash
jupyter notebook example_notebook.ipynb
```

## Evaluate Model
```bash
python evaluate.py
```

## Configuration
Edit `config.py` to customize:
- Model size (gpt2, gpt2-medium, gpt2-large)
- Training parameters (epochs, batch size, learning rate)
- Generation settings (temperature, top_k, top_p)

## Sample Output
```bash
python generate.py --product_name "Wireless Mouse" \
                   --features "Ergonomic, Rechargeable"  \
                   --num_sequences 3
```

For full documentation, see [README.md](README.md)
