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

# Add current directory to path for imports
if str(Path(__file__).parent) not in sys.path:
    sys.path.append(str(Path(__file__).parent))

from data.base_dataset import AISDataset
from data.triplet_sampler import TripletBatchSampler, construct_triplets
from models.base_model import create_model
from models.loss import TotalLoss
from util.metrics import calculate_metrics
from util.prototype_utils import build_prototype_library, predict_with_prototypes

def parse_args():
    """
    Parse command line arguments
    """
    parser = argparse.ArgumentParser(description='Train TN (Triplet Network) Model for Ship Type Classification')
    
    # Data parameters
    parser.add_argument('--data_dir', type=str, 
                       default=r'F:\Datasets\AIS_data\data_MMSI_match\tb_npz_normalized',
                       help='Directory containing NPZ files')
    parser.add_argument('--trajectory_length', type=int, default=512,
                       help='Length of trajectory sequence (default: 512)')
    parser.add_argument('--batch_size', type=int, default=35,
                       help='Batch size (default: 35, will be divided into C=7 classes)')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers (default: 4)')
    
    # Model parameters
    parser.add_argument('--model', type=str, default='TN',
                       help='Model name (default: TN)')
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
    parser.add_argument('--margin', type=float, default=0.5,
                       help='Margin for triplet loss (default: 0.5)')
    parser.add_argument('--lambda_reg', type=float, default=0.0,
                       help='Weight for inter-class regularization λ (default: 0.0, no regularization)')
    parser.add_argument('--delta', type=float, default=1.0,
                       help='Margin for inter-class regularization (default: 1.0)')
    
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
    parser.add_argument('--save_folder', type=str, default='TN_model',
                       help='Folder name for saving checkpoints (default: TN_model)')
    parser.add_argument('--save_freq', type=int, default=5,
                       help='Save checkpoint every N epochs (default: 5)')
    
    # Other parameters
    parser.add_argument('--random_seed', type=int, default=42,
                       help='Random seed (default: 42)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use (default: cuda if available, else cpu)')
    
    return parser.parse_args()




def train_epoch(model, dataloader, criterion, optimizer, device, dataset, lambda_reg=0.0):
    """
    Train for one epoch
    
    Returns:
        Dictionary with training metrics (loss only, no accuracy)
    """
    model.train()
    total_loss = 0.0
    total_triplet_loss = 0.0
    total_inter_loss = 0.0
    
    pbar = tqdm(dataloader, desc='Training')
    for batch_idx, batch in enumerate(pbar):
        # Construct triplets
        triplet_info = construct_triplets(batch, dataset, random_seed=42 + batch_idx)
        
        # Get anchor, positive, negative features
        anchor_features = torch.stack([torch.tensor(dataset.samples[idx]['features'], dtype=torch.float32) for idx in triplet_info['anchor_indices']])
        positive_features = torch.stack([torch.tensor(dataset.samples[idx]['features'], dtype=torch.float32) for idx in triplet_info['positive_indices']])
        negative_features = torch.stack([torch.tensor(dataset.samples[idx]['features'], dtype=torch.float32) for idx in triplet_info['negative_indices']])
        
        anchor_features = anchor_features.to(device)
        positive_features = positive_features.to(device)
        negative_features = negative_features.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        z_anchor = model(anchor_features)  # (batch, K, D)
        z_positive = model(positive_features)  # (batch, K, D)
        z_negative = model(negative_features)  # (batch, K, D)
        
        # Get all prototypes and labels for inter-class regularization
        if lambda_reg > 0:
            all_features = batch['features'].to(device)
            all_labels = batch['label']
            z_all = model(all_features)  # (batch, K, D)
            loss_dict = criterion(z_anchor, z_positive, z_negative, z_all, all_labels)
        else:
            loss_dict = criterion(z_anchor, z_positive, z_negative)
        
        loss = loss_dict['total']
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        total_triplet_loss += loss_dict['triplet'].item()
        total_inter_loss += loss_dict['inter'].item()
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'triplet': f'{loss_dict["triplet"].item():.4f}',
            'inter': f'{loss_dict["inter"].item():.4f}'
        })
    
    return {
        'loss': total_loss / len(dataloader),
        'triplet_loss': total_triplet_loss / len(dataloader),
        'inter_loss': total_inter_loss / len(dataloader)
    }


def validate(model, dataloader, device, train_dataset, num_prototypes=4, num_classes=7, prototype_library=None):
    """
    Validate model using prototype library
    
    Parameters:
        prototype_library: Pre-built prototype library. If None, will build from train_dataset.
    
    Returns:
        Dictionary with validation metrics (both sample-level and ship-level)
    """
    model.eval()
    
    # Build prototype library from training set if not provided
    if prototype_library is None:
        prototype_library = build_prototype_library(model, train_dataset, device, num_prototypes, num_classes)
    
    all_preds = []
    all_labels = []
    all_mmsis = []
    all_types = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Validation')
        for batch in pbar:
            features = batch['features']
            labels = batch['label']
            mmsis = batch['mmsi']
            types = batch['type'].numpy()
            
            # Predict using prototype library
            pred_classes = predict_with_prototypes(
                model, features, prototype_library, device, num_prototypes, num_classes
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
        'ship': ship_metrics,
        'prototype_library': prototype_library
    }


def main():
    args = parse_args()
    
    # Set random seed
    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.random_seed)
    
    print("=" * 60)
    print("TN (Triplet Network) Model Training for Ship Type Classification")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Data directory: {args.data_dir}")
    print(f"  Trajectory length: {args.trajectory_length}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Model: {args.model}")
    print(f"  Number of branches: {args.num_branches}")
    print(f"  Number of prototypes: {args.num_prototypes}")
    print(f"  Prototype dimension: {args.prototype_dim}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Margin: {args.margin}")
    print(f"  Lambda (inter-class reg): {args.lambda_reg}")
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
    
    # Create triplet batch sampler for training
    train_sampler = TripletBatchSampler(
        train_dataset,
        batch_size=args.batch_size,
        num_classes=args.num_classes,
        random_seed=args.random_seed
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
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
    criterion = TotalLoss(margin=args.margin, lambda_reg=args.lambda_reg, delta=args.delta)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Create save directory
    save_path = Path(args.save_dir) / args.save_folder
    save_path.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoints will be saved to: {save_path}\n")
    
    # Create training log file
    log_file = save_path / 'training_log.txt'
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("TN Model Training Log\n")
        f.write("=" * 80 + "\n")
        f.write(f"\nConfiguration:\n")
        f.write(f"  Data directory: {args.data_dir}\n")
        f.write(f"  Trajectory length: {args.trajectory_length}\n")
        f.write(f"  Batch size: {args.batch_size}\n")
        f.write(f"  Model: {args.model}\n")
        f.write(f"  Number of branches: {args.num_branches}\n")
        f.write(f"  Number of prototypes: {args.num_prototypes}\n")
        f.write(f"  Prototype dimension: {args.prototype_dim}\n")
        f.write(f"  Epochs: {args.epochs}\n")
        f.write(f"  Learning rate: {args.lr}\n")
        f.write(f"  Margin: {args.margin}\n")
        f.write(f"  Lambda (inter-class reg): {args.lambda_reg}\n")
        f.write(f"  Device: {args.device}\n")
        f.write(f"  Save folder: {args.save_folder}\n")
        f.write("\n" + "=" * 80 + "\n")
        f.write("Training Progress\n")
        f.write("=" * 80 + "\n")
        f.write(f"{'Epoch':<8} {'Split':<6} {'Loss':<10} {'Triplet':<10} {'Inter':<10} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1':<12}\n")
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
        
        # Train (no accuracy calculation)
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, args.device, train_dataset, args.lambda_reg)
        
        # Build prototype library from training set (shared for both train and test evaluation)
        print("Building prototype library from training set...")
        prototype_library = build_prototype_library(model, train_dataset, args.device, args.num_prototypes, args.num_classes)
        
        # Validate training set (compute metrics)
        train_eval_metrics = validate(model, train_loader, args.device, train_dataset, args.num_prototypes, args.num_classes, prototype_library=prototype_library)
        train_sample_metrics = train_eval_metrics['sample']
        train_ship_metrics = train_eval_metrics['ship']
        
        # Validate test set (compute metrics)
        test_metrics = validate(model, test_loader, args.device, train_dataset, args.num_prototypes, args.num_classes, prototype_library=prototype_library)
        test_sample_metrics = test_metrics['sample']
        test_ship_metrics = test_metrics['ship']
        
        # Print metrics
        print(f"\nTrain - Loss: {train_metrics['loss']:.4f}, "
              f"Triplet: {train_metrics['triplet_loss']:.4f}, "
              f"Inter: {train_metrics['inter_loss']:.4f}")
        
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
            'prototype_library': prototype_library,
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
                   f"{train_metrics['triplet_loss']:<10.4f} {train_metrics['inter_loss']:<10.4f} "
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

