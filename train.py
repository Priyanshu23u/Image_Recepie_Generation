# train.py - Complete training script for Recipe Generation Model
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
import os
import pickle
import numpy as np
from PIL import Image
from torchvision import transforms
import time
import json
from tqdm import tqdm

from Foodimg2Ing.args import get_parser
from Foodimg2Ing.model import get_model
from Foodimg2Ing.utils.metrics import compute_metrics, update_error_types
from Foodimg2Ing.utils.tb_visualizer import TensorboardWriter

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class RecipeDataset(Dataset):
    """Custom Dataset for Recipe1M or your custom dataset"""
    
    def __init__(self, data_dir, split='train', transform=None, max_samples=None):
        self.data_dir = data_dir
        self.split = split
        self.transform = transform
        
        # Load your dataset metadata
        self.load_dataset(max_samples)
        
    def load_dataset(self, max_samples=None):
        """Load dataset - modify this based on your dataset structure"""
        # Example structure - adapt to your dataset
        metadata_file = os.path.join(self.data_dir, f'{self.split}_metadata.json')
        
        if os.path.exists(metadata_file):
            with open(metadata_file, 'r') as f:
                self.data = json.load(f)
        else:
            # Create sample data structure if metadata doesn't exist
            self.create_sample_data()
        
        if max_samples:
            self.data = self.data[:max_samples]
            
        print(f"Loaded {len(self.data)} samples for {self.split} split")
    
    def create_sample_data(self):
        """Create sample data structure - replace with your data loading logic"""
        self.data = []
        # This is a placeholder - replace with actual data loading
        print("Warning: Using placeholder data. Please implement proper data loading.")
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Load image
        image_path = os.path.join(self.data_dir, 'images', item['image_path'])
        image = Image.open(image_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        # Load ingredients and instructions
        ingredients = torch.tensor(item['ingredients'], dtype=torch.long)
        instructions = torch.tensor(item['instructions'], dtype=torch.long)
        
        return {
            'image': image,
            'ingredients': ingredients,
            'instructions': instructions,
            'id': item.get('id', idx)
        }

def collate_fn(batch):
    """Custom collate function for batching"""
    images = torch.stack([item['image'] for item in batch])
    
    # Pad sequences to same length
    max_ingr_len = max([len(item['ingredients']) for item in batch])
    max_instr_len = max([len(item['instructions']) for item in batch])
    
    ingredients = torch.zeros(len(batch), max_ingr_len, dtype=torch.long)
    instructions = torch.zeros(len(batch), max_instr_len, dtype=torch.long)
    
    for i, item in enumerate(batch):
        ingredients[i, :len(item['ingredients'])] = item['ingredients']
        instructions[i, :len(item['instructions'])] = item['instructions']
    
    return {
        'images': images,
        'ingredients': ingredients,
        'instructions': instructions
    }

def get_data_transforms(args):
    """Get data augmentation transforms"""
    train_transforms = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.RandomCrop(args.crop_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transforms = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.CenterCrop(args.crop_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    return train_transforms, val_transforms

def get_data_loaders(args):
    """Create data loaders"""
    train_transforms, val_transforms = get_data_transforms(args)
    
    train_dataset = RecipeDataset(
        args.recipe1m_dir, 
        split='train', 
        transform=train_transforms,
        max_samples=args.max_train_samples if hasattr(args, 'max_train_samples') else None
    )
    
    val_dataset = RecipeDataset(
        args.recipe1m_dir, 
        split='val', 
        transform=val_transforms,
        max_samples=args.max_eval
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    return train_loader, val_loader

def get_optimizer_and_scheduler(model, args):
    """Create optimizer and learning rate scheduler"""
    # Separate parameters for different learning rates
    cnn_params = list(model.image_encoder.parameters())
    other_params = []
    
    for name, param in model.named_parameters():
        if 'image_encoder' not in name:
            other_params.append(param)
    
    # Different learning rates for CNN and other components
    optimizer = optim.Adam([
        {'params': other_params, 'lr': args.learning_rate},
        {'params': cnn_params, 'lr': args.learning_rate * args.scale_learning_rate_cnn}
    ], weight_decay=args.weight_decay)
    
    if args.decay_lr:
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, 
            step_size=args.lr_decay_every, 
            gamma=args.lr_decay_rate
        )
    else:
        scheduler = None
    
    return optimizer, scheduler

def train_epoch(model, train_loader, optimizer, args, epoch, writer=None):
    """Train for one epoch"""
    model.train()
    
    # Control CNN fine-tuning
    if args.finetune_after != -1 and epoch >= args.finetune_after:
        # Enable CNN training
        for param in model.image_encoder.parameters():
            param.requires_grad = True
        keep_cnn_gradients = True
    else:
        # Freeze CNN
        for param in model.image_encoder.parameters():
            param.requires_grad = False
        keep_cnn_gradients = False
    
    total_loss = 0
    total_samples = 0
    
    # Metrics tracking
    error_types = {'tp_i': 0, 'fp_i': 0, 'fn_i': 0, 'tn_i': 0, 
                   'tp_all': 0, 'fp_all': 0, 'fn_all': 0}
    ret_metrics = {'loss': [], 'iou': [], 'f1': []}
    
    progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.num_epochs}')
    
    for batch_idx, batch in enumerate(progress_bar):
        images = batch['images'].to(device)
        ingredients = batch['ingredients'].to(device)
        instructions = batch['instructions'].to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        losses = model(images, instructions, ingredients, 
                      keep_cnn_gradients=keep_cnn_gradients)
        
        # Compute total weighted loss
        total_batch_loss = 0
        loss_weights = args.loss_weight
        
        if 'recipe_loss' in losses:
            recipe_loss = losses['recipe_loss'].mean()
            total_batch_loss += loss_weights[0] * recipe_loss
        
        if 'ingr_loss' in losses:
            ingr_loss = losses['ingr_loss'].mean()
            total_batch_loss += loss_weights[1] * ingr_loss
        
        if 'eos_loss' in losses:
            eos_loss = losses['eos_loss'].mean()
            total_batch_loss += loss_weights[2] * eos_loss
        
        if 'card_penalty' in losses:
            card_penalty = losses['card_penalty'].mean()
            total_batch_loss += loss_weights[3] * card_penalty
        
        # Backward pass
        total_batch_loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Update metrics
        batch_size = images.size(0)
        total_loss += total_batch_loss.item() * batch_size
        total_samples += batch_size
        
        # Update progress bar
        progress_bar.set_postfix({
            'Loss': f'{total_batch_loss.item():.4f}',
            'Avg_Loss': f'{total_loss/total_samples:.4f}'
        })
        
        # Log to tensorboard
        if writer and batch_idx % args.log_step == 0:
            global_step = epoch * len(train_loader) + batch_idx
            writer.add_scalar('Train/BatchLoss', total_batch_loss.item(), global_step)
            writer.add_scalar('Train/LearningRate', optimizer.param_groups[0]['lr'], global_step)
    
    avg_loss = total_loss / total_samples
    return avg_loss, ret_metrics

def validate(model, val_loader, args, epoch, writer=None):
    """Validate the model"""
    model.eval()
    
    total_loss = 0
    total_samples = 0
    
    # Metrics tracking
    error_types = {'tp_i': 0, 'fp_i': 0, 'fn_i': 0, 'tn_i': 0, 
                   'tp_all': 0, 'fp_all': 0, 'fn_all': 0}
    ret_metrics = {'loss': [], 'iou': [], 'f1': []}
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(val_loader, desc='Validation')):
            images = batch['images'].to(device)
            ingredients = batch['ingredients'].to(device)
            instructions = batch['instructions'].to(device)
            
            # Forward pass
            losses = model(images, instructions, ingredients)
            
            # Compute total loss
            total_batch_loss = 0
            loss_weights = args.loss_weight
            
            if 'recipe_loss' in losses:
                recipe_loss = losses['recipe_loss'].mean()
                total_batch_loss += loss_weights[0] * recipe_loss
            
            if 'ingr_loss' in losses:
                ingr_loss = losses['ingr_loss'].mean()
                total_batch_loss += loss_weights[1] * ingr_loss
            
            if 'eos_loss' in losses:
                eos_loss = losses['eos_loss'].mean()
                total_batch_loss += loss_weights[2] * eos_loss
            
            if 'card_penalty' in losses:
                card_penalty = losses['card_penalty'].mean()
                total_batch_loss += loss_weights[3] * card_penalty
            
            batch_size = images.size(0)
            total_loss += total_batch_loss.item() * batch_size
            total_samples += batch_size
            
            # Store IoU for metrics
            if 'iou' in losses:
                ret_metrics['iou'].extend(losses['iou'].cpu().numpy())
    
    avg_loss = total_loss / total_samples
    avg_iou = np.mean(ret_metrics['iou']) if ret_metrics['iou'] else 0
    
    # Log to tensorboard
    if writer:
        writer.add_scalar('Val/Loss', avg_loss, epoch)
        writer.add_scalar('Val/IoU', avg_iou, epoch)
    
    return avg_loss, avg_iou, ret_metrics

def save_checkpoint(model, optimizer, scheduler, epoch, best_metric, args, is_best=False):
    """Save model checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'best_metric': best_metric,
        'args': args
    }
    
    # Create save directory
    save_dir = os.path.join(args.save_dir, args.project_name, args.model_name)
    os.makedirs(save_dir, exist_ok=True)
    
    # Save latest checkpoint
    checkpoint_path = os.path.join(save_dir, 'checkpoint_latest.pth')
    torch.save(checkpoint, checkpoint_path)
    
    # Save best model
    if is_best:
        best_path = os.path.join(save_dir, 'modelbest.ckpt')
        torch.save(model.state_dict(), best_path)
        print(f"New best model saved with metric: {best_metric:.4f}")

def load_checkpoint(model, optimizer, scheduler, args):
    """Load checkpoint for resuming training"""
    save_dir = os.path.join(args.save_dir, args.project_name, args.model_name)
    checkpoint_path = os.path.join(save_dir, 'checkpoint_latest.pth')
    
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if scheduler and checkpoint['scheduler_state_dict']:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        start_epoch = checkpoint['epoch'] + 1
        best_metric = checkpoint['best_metric']
        
        print(f"Resumed training from epoch {start_epoch}")
        return start_epoch, best_metric
    else:
        print("No checkpoint found, starting from scratch")
        return 0, float('inf') if args.es_metric == 'loss' else 0

def main():
    # Parse arguments
    args = get_parser()
    
    # Override some default arguments for training
    args.batch_size = getattr(args, 'batch_size', 16)  # Reduce if GPU memory is limited
    args.num_epochs = getattr(args, 'num_epochs', 100)
    args.learning_rate = getattr(args, 'learning_rate', 1e-4)
    args.save_dir = getattr(args, 'save_dir', './checkpoints')
    args.recipe1m_dir = getattr(args, 'recipe1m_dir', './data')  # Update with your data path
    
    print("Training Configuration:")
    print(f"Device: {device}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Learning Rate: {args.learning_rate}")
    print(f"Number of Epochs: {args.num_epochs}")
    
    # Load vocabularies - adjust paths as needed
    data_dir = args.aux_data_dir
    with open(os.path.join(data_dir, 'ingr_vocab.pkl'), 'rb') as f:
        ingr_vocab = pickle.load(f)
    with open(os.path.join(data_dir, 'instr_vocab.pkl'), 'rb') as f:
        instr_vocab = pickle.load(f)
    
    ingr_vocab_size = len(ingr_vocab)
    instrs_vocab_size = len(instr_vocab)
    
    print(f"Ingredient vocabulary size: {ingr_vocab_size}")
    print(f"Instruction vocabulary size: {instrs_vocab_size}")
    
    # Create model
    model = get_model(args, ingr_vocab_size, instrs_vocab_size)
    model.to(device)
    
    # Create data loaders
    train_loader, val_loader = get_data_loaders(args)
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    
    # Create optimizer and scheduler
    optimizer, scheduler = get_optimizer_and_scheduler(model, args)
    
    # Setup tensorboard logging
    if args.tensorboard:
        log_dir = os.path.join('logs', args.project_name, args.model_name)
        writer = SummaryWriter(log_dir)
    else:
        writer = None
    
    # Resume training if specified
    start_epoch = 0
    best_metric = float('inf') if args.es_metric == 'loss' else 0
    
    if args.resume:
        start_epoch, best_metric = load_checkpoint(model, optimizer, scheduler, args)
    
    # Training loop
    patience_counter = 0
    
    for epoch in range(start_epoch, args.num_epochs):
        print(f"\nEpoch {epoch+1}/{args.num_epochs}")
        
        # Train
        train_loss, train_metrics = train_epoch(
            model, train_loader, optimizer, args, epoch, writer
        )
        
        # Validate
        val_loss, val_iou, val_metrics = validate(
            model, val_loader, args, epoch, writer
        )
        
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}")
        
        # Learning rate scheduling
        if scheduler:
            scheduler.step()
        
        # Check for best model
        current_metric = val_loss if args.es_metric == 'loss' else val_iou
        is_best = False
        
        if args.es_metric == 'loss':
            if current_metric < best_metric:
                best_metric = current_metric
                is_best = True
                patience_counter = 0
            else:
                patience_counter += 1
        else:  # IoU or other metrics (higher is better)
            if current_metric > best_metric:
                best_metric = current_metric
                is_best = True
                patience_counter = 0
            else:
                patience_counter += 1
        
        # Save checkpoint
        save_checkpoint(model, optimizer, scheduler, epoch, best_metric, args, is_best)
        
        # Early stopping
        if patience_counter >= args.patience:
            print(f"Early stopping triggered after {args.patience} epochs without improvement")
            break
    
    print("\nTraining completed!")
    print(f"Best {args.es_metric}: {best_metric:.4f}")
    
    if writer:
        writer.close()

if __name__ == '__main__':
    main()
