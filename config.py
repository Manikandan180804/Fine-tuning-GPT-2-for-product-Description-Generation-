"""
Configuration file for GPT-2 fine-tuning on product descriptions
"""

class Config:
    # Model Configuration
    MODEL_NAME = "gpt2"  # Options: gpt2, gpt2-medium, gpt2-large, gpt2-xl
    MAX_LENGTH = 256  # Maximum sequence length
    
    # Training Configuration
    BATCH_SIZE = 8
    LEARNING_RATE = 5e-5
    NUM_EPOCHS = 3
    WARMUP_STEPS = 500
    WEIGHT_DECAY = 0.01
    GRADIENT_ACCUMULATION_STEPS = 4
    
    # Data Configuration
    TRAIN_DATA_PATH = "data/train.csv"
    VAL_DATA_PATH = "data/val.csv"
    TEST_DATA_PATH = "data/test.csv"
    TRAIN_SPLIT_RATIO = 0.8
    VAL_SPLIT_RATIO = 0.1
    
    # Output Configuration
    OUTPUT_DIR = "output"
    MODEL_SAVE_DIR = "models/gpt2-product-description"
    CHECKPOINT_DIR = "checkpoints"
    LOG_DIR = "logs"
    
    # Generation Configuration
    TEMPERATURE = 0.7
    TOP_K = 50
    TOP_P = 0.95
    NUM_RETURN_SEQUENCES = 3
    
    # Evaluation Configuration
    EVAL_STEPS = 500
    SAVE_STEPS = 500
    LOGGING_STEPS = 100
    
    # Other
    SEED = 42
    USE_FP16 = True  # Mixed precision training
    DATALOADER_NUM_WORKERS = 4
