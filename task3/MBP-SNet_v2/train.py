import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
from pathlib import Path
import os
import sys
import numpy as np
from tqdm import tqdm
import random

# Add current directory to path for imports
if str(Path(__file__).parent) not in sys.path:
    sys.path.append(str(Path(__file__).parent))

from data.base_dataset import AISDataset
from models.base_model import create_model
from models.loss import TotalLoss
from util.metrics import calculate_metrics
from util.prototype_utils import predict_with_class_prototypes

def parse_args():
    """
    Parse command line arguments
    """
    parser = argparse.ArgumentParser(description='Train MBP-SNet Model for Ship Type Classification')
    
    # Data parameters
    parser.add_argument('--data_dir', type=str, 
                       default=r'F:\Datasets\AIS_data\data_MMSI_match\tb_npz_normalized',
                       help='Directory containing NPZ files')
    parser.add_argument('--trajectory_length', type=int, default=512,
                       help='Length of trajectory sequence (default: 512)')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size (default: 32)')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers (default: 4)')
    
    # Model parameters
    parser.add_argument('--model', type=str, default='MBP-SNet',
                       help='Model name (default: MBP-SNet)')
    parser.add_argument('--num_features', type=int, default=6,
                       help='Number of features per time step (default: 6)')
    parser.add_argument('--num_classes', type=int, default=7,
                       help='Number of classes (default: 7)')
    parser.add_argument('--num_branches', type=int, default=3,
                       help='Number of parallel TCN branches (default: 3, range: 1-5)')
    parser.add_argument('--num_prototypes', type=int, default=4,
                       help='Number of prototypes K (default: 4)')
    parser.add_argument('--prototype_dim', type=int, default=128,
                       help='Dimension of each prototype D (default: 128)')
    parser.add_argument('--num_channels', type=int, nargs='+', default=[64, 128, 256],
                       help='Channel sizes for TCN layers (default: [64, 128, 256])')
    parser.add_argument('--dropout', type=float, default=0.2,
                       help='Dropout rate (default: 0.2)')
    parser.add_argument('--alpha', type=float, default=0.5,
                       help='Weight for local component in attention (default: 0.5)')
    
    # Loss parameters
    parser.add_argument('--beta', type=float, default=0.5,
                       help='Margin for metric loss β (default: 0.5)')
    parser.add_argument('--lambda_cover', type=float, default=0.1,
                       help='Weight for cover loss λ (default: 0.1)')
    parser.add_argument('--delta', type=float, default=0.5,
                       help='Similarity threshold for cover loss δ (default: 0.5)')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs (default: 50)')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate (default: 0.001)')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                       help='Weight decay (default: 1e-5)')
    
    # Save parameters
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                       help='Directory to save checkpoints (default: checkpoints)')
    parser.add_argument('--save_folder', type=str, default='MBP-SNet_model',
                       help='Folder name for saving checkpoints (default: MBP-SNet_model)')
    parser.add_argument('--save_freq', type=int, default=5,
                       help='Save checkpoint every N epochs (default: 5)')
    
    # Other parameters
    parser.add_argument('--random_seed', type=int, default=42,
                       help='Random seed (default: 42)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use (default: cuda if available, else cpu)')
    
    return parser.parse_args()


def train_epoch(model, dataloader, criterion, optimizer, device, num_classes):
    """
    Train for one epoch
    
    Returns:
        Dictionary with training metrics (loss only, no accuracy)
    """
    model.train()
    total_loss = 0.0
    total_metric_loss = 0.0
    total_cover_loss = 0.0
    
    pbar = tqdm(dataloader, desc='Training')
    for batch_idx, batch in enumerate(pbar):
        features = batch['features'].to(device)  # (batch, trajectory_length, num_features)
        labels = batch['label']  # (batch, num_classes) or (batch,)
        type_indices = batch['type_idx'].to(device)  # (batch,) - Convert to tensor and move to device
        
        # Forward pass
        optimizer.zero_grad()
        sample_prototypes = model(features)  # (batch, K, D)
        
        # Get class prototypes table
        class_prototypes = model.get_class_prototypes()  # (num_classes, K, D)
        
        # Compute loss
        loss_dict = criterion(sample_prototypes, type_indices, class_prototypes)
        loss = loss_dict['total']
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        total_metric_loss += loss_dict['metric'].item()
        total_cover_loss += loss_dict['cover'].item()
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'metric': f'{loss_dict["metric"].item():.4f}',
            'cover': f'{loss_dict["cover"].item():.4f}'
        })
    
    return {
        'loss': total_loss / len(dataloader),
        'metric_loss': total_metric_loss / len(dataloader),
        'cover_loss': total_cover_loss / len(dataloader)
    }


def validate(model, dataloader, device, num_prototypes=4, num_classes=7):
    """
    Validate model using class prototypes table
    
    Returns:
        Dictionary with validation metrics (both sample-level and ship-level)
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_mmsis = []
    all_types = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Validation')
        for batch in pbar:
            features = batch['features']  # (batch, trajectory_length, num_features)
            labels = batch['label']
            mmsis = batch['mmsi']
            types = batch['type'].numpy()
            
            # Predict using class prototypes table
            pred_classes = predict_with_class_prototypes(
                model, features, device, num_prototypes, num_classes
            )
            
            # Convert labels to class indices
            if len(labels.shape) > 1:
                true_classes = np.argmax(labels.numpy(), axis=1)
            else:
                true_classes = labels.numpy()
            
            all_preds.extend(pred_classes)
            all_labels.extend(true_classes)
            all_mmsis.extend(mmsis)
            all_types.extend(types)
    
    # Calculate sample-level metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    sample_metrics = calculate_metrics(all_labels, all_preds)
    
    # Calculate ship-level metrics
    from collections import defaultdict
    ship_predictions = defaultdict(list)
    ship_true_labels = {}
    
    for i, mmsi in enumerate(all_mmsis):
        ship_predictions[mmsi].append(all_preds[i])
        if mmsi not in ship_true_labels:
            ship_true_labels[mmsi] = all_labels[i]
    
    ship_pred_classes = []
    ship_true_classes = []
    for mmsi in ship_predictions.keys():
        preds_for_ship = ship_predictions[mmsi]
        ship_pred_class = max(set(preds_for_ship), key=preds_for_ship.count)
        ship_pred_classes.append(ship_pred_class)
        ship_true_classes.append(ship_true_labels[mmsi])
    
    ship_metrics = calculate_metrics(np.array(ship_true_classes), np.array(ship_pred_classes))
    
    return {
        'sample': sample_metrics,
        'ship': ship_metrics
    }


def main():
    args = parse_args()
    
    # Set random seed
    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)
    random.seed(args.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.random_seed)
    
    print("=" * 60)
    print("MBP-SNet Model Training for Ship Type Classification")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Data directory: {args.data_dir}")
    print(f"  Trajectory length: {args.trajectory_length}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Model: {args.model}")
    print(f"  Number of branches: {args.num_branches}")
    print(f"  Number of prototypes: {args.num_prototypes}")
    print(f"  Prototype dimension: {args.prototype_dim}")
    print(f"  Number of classes: {args.num_classes}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Beta (metric loss margin): {args.beta}")
    print(f"  Lambda (cover loss weight): {args.lambda_cover}")
    print(f"  Delta (cover loss threshold): {args.delta}")
    print(f"  Device: {args.device}")
    print(f"  Save folder: {args.save_folder}\n")
    
    # Create datasets
    print("Loading datasets...")
    train_dataset = AISDataset(
        data_dir=args.data_dir,
        trajectory_length=args.trajectory_length,
        mode='train',
        random_seed=args.random_seed
    )
    
    test_dataset = AISDataset(
        data_dir=args.data_dir,
        trajectory_length=args.trajectory_length,
        mode='test',
        random_seed=args.random_seed
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True if args.device == 'cuda' else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if args.device == 'cuda' else False
    )
    
    # Create model
    print(f"\nCreating model: {args.model}...")
    model = create_model(
        model_name=args.model,
        trajectory_length=args.trajectory_length,
        num_features=args.num_features,
        num_branches=args.num_branches,
        num_prototypes=args.num_prototypes,
        prototype_dim=args.prototype_dim,
        num_classes=args.num_classes,
        num_channels=args.num_channels,
        dropout=args.dropout,
        alpha=args.alpha
    )
    model = model.to(args.device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}\n")
    
    # Loss and optimizer
    criterion = TotalLoss(beta=args.beta, lambda_cover=args.lambda_cover, delta=args.delta)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Create save directory
    save_path = Path(args.save_dir) / args.save_folder
    save_path.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoints will be saved to: {save_path}\n")
    
    # Create training log file
    log_file = save_path / 'training_log.txt'
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("MBP-SNet Model Training Log\n")
        f.write("=" * 80 + "\n")
        f.write(f"\nConfiguration:\n")
        f.write(f"  Data directory: {args.data_dir}\n")
        f.write(f"  Trajectory length: {args.trajectory_length}\n")
        f.write(f"  Batch size: {args.batch_size}\n")
        f.write(f"  Model: {args.model}\n")
        f.write(f"  Number of branches: {args.num_branches}\n")
        f.write(f"  Number of prototypes: {args.num_prototypes}\n")
        f.write(f"  Prototype dimension: {args.prototype_dim}\n")
        f.write(f"  Number of classes: {args.num_classes}\n")
        f.write(f"  Epochs: {args.epochs}\n")
        f.write(f"  Learning rate: {args.lr}\n")
        f.write(f"  Beta (metric loss margin): {args.beta}\n")
        f.write(f"  Lambda (cover loss weight): {args.lambda_cover}\n")
        f.write(f"  Delta (cover loss threshold): {args.delta}\n")
        f.write(f"  Device: {args.device}\n")
        f.write(f"  Save folder: {args.save_folder}\n")
        f.write("\n" + "=" * 80 + "\n")
        f.write("Training Progress\n")
        f.write("=" * 80 + "\n")
        f.write(f"{'Epoch':<8} {'Split':<6} {'Loss':<10} {'Metric':<10} {'Cover':<10} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1':<12}\n")
        f.write(f"{'Note: Train(S) = Train (Sample-level), Train(M) = Train (Ship-level)'}\n")
        f.write(f"{'      Test(S) = Test (Sample-level), Test(M) = Test (Ship-level)'}\n")
        f.write("-" * 80 + "\n")
    
    # Training loop
    best_test_acc_sample = 0.0
    best_test_acc_ship = 0.0
    best_epoch_sample = 0
    best_epoch_ship = 0
    
    print("=" * 60)
    print("Starting Training")
    print("=" * 60)
    
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-" * 60)
        
        # Debug: Print class prototypes statistics before training
        if epoch == 1:
            with torch.no_grad():
                class_proto = model.get_class_prototypes()
                print(f"Class prototypes stats (before training): mean={class_proto.mean().item():.6f}, std={class_proto.std().item():.6f}")
                print(f"Class prototypes requires_grad: {class_proto.requires_grad}")
        
        # Train
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, args.device, args.num_classes)
        
        # Debug: Print class prototypes statistics after training
        if epoch <= 3:
            with torch.no_grad():
                class_proto = model.get_class_prototypes()
                print(f"Class prototypes stats (after training): mean={class_proto.mean().item():.6f}, std={class_proto.std().item():.6f}")
                # Check if prototypes changed
                if epoch == 1:
                    first_epoch_proto = class_proto.clone()
                else:
                    diff = (class_proto - first_epoch_proto).abs().mean().item()
                    print(f"Class prototypes change from epoch 1: {diff:.6f}")
        
        # Validate training set
        train_eval_metrics = validate(model, train_loader, args.device, args.num_prototypes, args.num_classes)
        train_sample_metrics = train_eval_metrics['sample']
        train_ship_metrics = train_eval_metrics['ship']
        
        # Validate test set
        test_metrics = validate(model, test_loader, args.device, args.num_prototypes, args.num_classes)
        test_sample_metrics = test_metrics['sample']
        test_ship_metrics = test_metrics['ship']
        
        # Debug: Check prediction distribution for first few epochs
        if epoch <= 3:
            model.eval()
            with torch.no_grad():
                # Get a small batch for debugging
                sample_batch = next(iter(test_loader))
                sample_features = sample_batch['features'][:5].to(args.device)  # First 5 samples
                sample_prototypes = model(sample_features)
                class_prototypes = model.get_class_prototypes()
                
                # Compute distances for debugging
                distances_debug = []
                for class_idx in range(args.num_classes):
                    class_proto = class_prototypes[class_idx]
                    for b in range(sample_features.shape[0]):
                        sample_proto = sample_prototypes[b]
                        from models.loss import avg_min_distance
                        dist = avg_min_distance(sample_proto, class_proto)
                        distances_debug.append(dist.item())
                
                print(f"Debug: Sample distances to classes (first sample): {distances_debug[:args.num_classes]}")
                print(f"Debug: Predicted class for first sample: {np.argmin(distances_debug[:args.num_classes])}")
        
        # Print metrics
        print(f"\nTrain - Loss: {train_metrics['loss']:.4f}, "
              f"Metric: {train_metrics['metric_loss']:.4f}, "
              f"Cover: {train_metrics['cover_loss']:.4f}")
        
        print(f"Train (Sample) - Acc: {train_sample_metrics['accuracy']:.4f}, "
              f"Precision: {train_sample_metrics['precision']:.4f}, "
              f"Recall: {train_sample_metrics['recall']:.4f}, "
              f"F1: {train_sample_metrics['f1']:.4f}")
        
        print(f"Train (Ship)   - Acc: {train_ship_metrics['accuracy']:.4f}, "
              f"Precision: {train_ship_metrics['precision']:.4f}, "
              f"Recall: {train_ship_metrics['recall']:.4f}, "
              f"F1: {train_ship_metrics['f1']:.4f}")
        
        print(f"Test (Sample) - Acc: {test_sample_metrics['accuracy']:.4f}, "
              f"Precision: {test_sample_metrics['precision']:.4f}, "
              f"Recall: {test_sample_metrics['recall']:.4f}, "
              f"F1: {test_sample_metrics['f1']:.4f}")
        
        print(f"Test (Ship)   - Acc: {test_ship_metrics['accuracy']:.4f}, "
              f"Precision: {test_ship_metrics['precision']:.4f}, "
              f"Recall: {test_ship_metrics['recall']:.4f}, "
              f"F1: {test_ship_metrics['f1']:.4f}")
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_metrics': train_metrics,
            'train_eval_metrics': train_eval_metrics,
            'test_metrics': test_metrics,
            'args': vars(args)
        }
        
        # Save latest
        latest_path = save_path / 'latest.pth'
        torch.save(checkpoint, latest_path)
        
        # Save best (based on sample-level test accuracy)
        if test_sample_metrics['accuracy'] > best_test_acc_sample:
            best_test_acc_sample = test_sample_metrics['accuracy']
            best_epoch_sample = epoch
            best_path_sample = save_path / 'best_by_sample.pth'
            torch.save(checkpoint, best_path_sample)
            print(f"  [*] New best model (sample-level) saved! (Test Acc: {best_test_acc_sample:.4f})")
        
        # Save best (based on ship-level test accuracy)
        if test_ship_metrics['accuracy'] > best_test_acc_ship:
            best_test_acc_ship = test_ship_metrics['accuracy']
            best_epoch_ship = epoch
            best_path_ship = save_path / 'best_by_ship.pth'
            torch.save(checkpoint, best_path_ship)
            print(f"  [*] New best model (ship-level) saved! (Test Acc: {best_test_acc_ship:.4f})")
        
        # Write metrics to log file
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(f"{epoch:<8} {'Train':<6} {train_metrics['loss']:<10.4f} "
                   f"{train_metrics['metric_loss']:<10.4f} {train_metrics['cover_loss']:<10.4f} "
                   f"{'':<12} {'':<12} {'':<12} {'':<12}\n")
            f.write(f"{'':<8} {'Train(S)':<6} {'':<10} {'':<10} {'':<10} "
                   f"{train_sample_metrics['accuracy']:<12.4f} {train_sample_metrics['precision']:<12.4f} "
                   f"{train_sample_metrics['recall']:<12.4f} {train_sample_metrics['f1']:<12.4f}\n")
            f.write(f"{'':<8} {'Train(M)':<6} {'':<10} {'':<10} {'':<10} "
                   f"{train_ship_metrics['accuracy']:<12.4f} {train_ship_metrics['precision']:<12.4f} "
                   f"{train_ship_metrics['recall']:<12.4f} {train_ship_metrics['f1']:<12.4f}\n")
            f.write(f"{'':<8} {'Test(S)':<6} {'':<10} {'':<10} {'':<10} "
                   f"{test_sample_metrics['accuracy']:<12.4f} {test_sample_metrics['precision']:<12.4f} "
                   f"{test_sample_metrics['recall']:<12.4f} {test_sample_metrics['f1']:<12.4f}\n")
            f.write(f"{'':<8} {'Test(M)':<6} {'':<10} {'':<10} {'':<10} "
                   f"{test_ship_metrics['accuracy']:<12.4f} {test_ship_metrics['precision']:<12.4f} "
                   f"{test_ship_metrics['recall']:<12.4f} {test_ship_metrics['f1']:<12.4f}\n")
            if test_sample_metrics['accuracy'] == best_test_acc_sample:
                f.write(f"{'':<8} {'[*] Best model (sample-level, epoch ' + str(epoch) + ')':<80}\n")
            if test_ship_metrics['accuracy'] == best_test_acc_ship:
                f.write(f"{'':<8} {'[*] Best model (ship-level, epoch ' + str(epoch) + ')':<80}\n")
            f.write("-" * 80 + "\n")
        
        # Save periodic checkpoint
        if epoch % args.save_freq == 0:
            epoch_path = save_path / f'epoch_{epoch}.pth'
            torch.save(checkpoint, epoch_path)
            print(f"  [*] Checkpoint saved: epoch_{epoch}.pth")
    
    # Write final summary to log file
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write("\n" + "=" * 80 + "\n")
        f.write("Training Summary\n")
        f.write("=" * 80 + "\n")
        f.write(f"Total epochs: {args.epochs}\n")
        f.write(f"Best test accuracy (sample-level): {best_test_acc_sample:.4f} (epoch {best_epoch_sample})\n")
        f.write(f"Best test accuracy (ship-level): {best_test_acc_ship:.4f} (epoch {best_epoch_ship})\n")
        f.write(f"Checkpoints saved to: {save_path}\n")
        f.write("=" * 80 + "\n")
    
    print("\n" + "=" * 60)
    print("Training Completed!")
    print("=" * 60)
    print(f"Best test accuracy (sample-level): {best_test_acc_sample:.4f} (epoch {best_epoch_sample})")
    print(f"Best test accuracy (ship-level): {best_test_acc_ship:.4f} (epoch {best_epoch_ship})")
    print(f"Checkpoints saved to: {save_path}")
    print(f"Training log saved to: {log_file}")
    print("=" * 60 + "\n")


if __name__ == '__main__':
    main()

