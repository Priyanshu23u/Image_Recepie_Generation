# finetune.py - Fine-tuning script for pre-trained models
import torch
import os
import argparse
from train import main, get_parser

def setup_finetuning_args():
    """Setup arguments specifically for fine-tuning"""
    args = get_parser()
    
    # Fine-tuning specific settings
    args.learning_rate = 1e-5  # Lower learning rate for fine-tuning
    args.num_epochs = 50  # Fewer epochs for fine-tuning
    args.finetune_after = 0  # Start fine-tuning CNN from beginning
    args.scale_learning_rate_cnn = 0.1  # Even lower CNN learning rate
    args.weight_decay = 1e-4  # Add some regularization
    
    # Load pre-trained model
    args.transfer_from = 'modelbest.ckpt'  # Path to your pre-trained model
    args.resume = True  # Resume from checkpoint
    
    # Adjust loss weights for fine-tuning
    args.loss_weight = [1.0, 1.0, 0.1, 0.1]  # Focus more on ingredients
    
    return args

if __name__ == '__main__':
    print("Starting fine-tuning...")
    
    # Setup fine-tuning arguments
    import sys
    sys.argv = ['finetune.py']  # Override command line args
    
    # Run training with fine-tuning settings
    main()
