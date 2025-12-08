

#train_cnn.py

"""
python3 train_cnn.py \
    --name combined-12classes-resnet18 \
    --dataset combined \
    --img_size 224 \
    --train_batch_size 512 \
    --eval_batch_size 512 \
    --learning_rate 0.0001 \
    --num_epochs 30
"""


from __future__ import absolute_import, division, print_function

import logging
import argparse
import os
import random
import numpy as np

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from models.resnet_simple import ResNet18_12Classes
from utils.data_utils import get_loader

logger = logging.getLogger(__name__)

class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def simple_accuracy(preds, labels):
    return (preds == labels).mean()

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def save_model(args, model):
    model_checkpoint = os.path.join(args.output_dir, f"{args.name}_checkpoint.pth")
    torch.save(model.state_dict(), model_checkpoint)
    logger.info(f"Saved model checkpoint to {args.output_dir}")

def train_epoch(model, train_loader, optimizer, criterion, device):
    model.train()
    losses = AverageMeter()
    
    for images, labels in tqdm(train_loader, desc="Training"):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        loss = model(images, labels)
        loss.backward()
        optimizer.step()
        
        losses.update(loss.item())
    
    return losses.avg

def validate(model, test_loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Validating"):
            images, labels = images.to(device), labels.to(device)
            logits, _ = model(images)
            preds = torch.argmax(logits, dim=-1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = simple_accuracy(np.array(all_preds), np.array(all_labels))
    return accuracy

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Name of this run")
    parser.add_argument("--dataset", choices=["cifar10", "cifar100", "hymenoptera", "combined"], 
                        default="combined", help="Which dataset")
    parser.add_argument("--output_dir", default="output_cnn", type=str)
    parser.add_argument("--img_size", default=224, type=int)
    parser.add_argument("--train_batch_size", default=64, type=int)
    parser.add_argument("--eval_batch_size", default=64, type=int)
    parser.add_argument("--learning_rate", default=0.001, type=float)
    parser.add_argument("--num_epochs", default=50, type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local_rank", type=int, default=-1)
    
    args = parser.parse_args()
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.device = device
    args.n_gpu = torch.cuda.device_count()
    
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        level=logging.INFO
    )
    
    logger.info(f"Device: {device}, n_gpu: {args.n_gpu}")
    
    # Class names
    class_names = [
        'airplane', 'automobile', 'bird', 'cat', 'deer',
        'dog', 'frog', 'horse', 'ship', 'truck',
        'ants', 'bees'
    ]
    
    # Determine num_classes
    if args.dataset == "cifar10":
        num_classes = 10
    elif args.dataset == "cifar100":
        num_classes = 100
    elif args.dataset == "hymenoptera":
        num_classes = 2
    elif args.dataset == "combined":
        num_classes = 12
    else:
        num_classes = 10
    
    # Load data
    train_loader, test_loader = get_loader(args)
    

    print("\n" + "=" * 80)
    print("Computing class weights for imbalanced data...")
    print("=" * 80)
    
    train_labels = []
    for _, labels in train_loader:
        train_labels.extend(labels.cpu().numpy())
    train_labels = np.array(train_labels)
    
    class_counts = np.bincount(train_labels, minlength=num_classes)
    

    total_samples = len(train_labels)
    class_weights = total_samples / (num_classes * class_counts)
    

    class_weights = np.sqrt(class_weights)
    
    class_weights = torch.FloatTensor(class_weights).to(device)
    
    print("\nClass distribution and weights:")
    print(f"{'Class':<4} {'Name':<12} {'Count':>6} {'%':>6} {'Weight':>8}")
    print("-" * 80)
    for i in range(num_classes):
        pct = 100.0 * class_counts[i] / total_samples
        print(f"{i:<4} {class_names[i]:<12} {class_counts[i]:>6} {pct:>5.2f}% {class_weights[i]:>7.2f}")
    print("=" * 80 + "\n")
    
    # Create model
    model = ResNet18_12Classes(num_classes=num_classes).to(device)
    
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total Parameters: {num_params/1e6:.2f}M")
    
    # Optimizer and criterion with class weights
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)  
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)
    
    # TensorBoard
    writer = SummaryWriter(log_dir=os.path.join("logs_cnn", args.name))
    
    # Training loop
    best_acc = 0.0
    logger.info("***** Running training *****")
    logger.info(f"  Num epochs = {args.num_epochs}")
    logger.info(f"  Batch size = {args.train_batch_size}")
    logger.info(f"  Using weighted CrossEntropyLoss")
    
    for epoch in range(args.num_epochs):
        logger.info(f"\nEpoch {epoch + 1}/{args.num_epochs}")
        
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        
        # Validate
        accuracy = validate(model, test_loader, device)
        
        scheduler.step()
        
        logger.info(f"Train Loss: {train_loss:.4f}")
        logger.info(f"Val Accuracy: {accuracy:.4f}")
        
        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("val/accuracy", accuracy, epoch)
        
        # Save best model
        if accuracy > best_acc:
            best_acc = accuracy
            save_model(args, model)
            logger.info(f"✓ Saved best model with accuracy: {best_acc:.4f}")
    
    writer.close()
    logger.info(f"\nTraining complete! Best accuracy: {best_acc:.4f}")

if __name__ == "__main__":
    main()