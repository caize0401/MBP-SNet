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
from models.base_model import create_model
from util.metrics import calculate_metrics

def parse_args():
    """
    Parse command line arguments
    """
    parser = argparse.ArgumentParser(description='Train LSTM Model for Ship Type Classification')
    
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
    parser.add_argument('--model', type=str, default='LSTM',
                       help='Model name (default: LSTM)')
    parser.add_argument('--num_features', type=int, default=6,
                       help='Number of features per time step (default: 6)')
    parser.add_argument('--num_classes', type=int, default=7,
                       help='Number of classes (default: 7)')
    parser.add_argument('--hidden_size', type=int, default=128,
                       help='Hidden size of LSTM (default: 128)')
    parser.add_argument('--num_layers', type=int, default=2,
                       help='Number of LSTM layers (default: 2)')
    parser.add_argument('--dropout', type=float, default=0.2,
                       help='Dropout rate (default: 0.2)')
    parser.add_argument('--bidirectional', action='store_true', default=True,
                       help='Use bidirectional LSTM (default: True)')
    parser.add_argument('--no_bidirectional', dest='bidirectional', action='store_false',
                       help='Disable bidirectional LSTM')
    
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
    parser.add_argument('--save_folder', type=str, default='LSTM_model',
                       help='Folder name for saving checkpoints (default: LSTM_model)')
    parser.add_argument('--save_freq', type=int, default=5,
                       help='Save checkpoint every N epochs (default: 5)')
    
    # Other parameters
    parser.add_argument('--random_seed', type=int, default=42,
                       help='Random seed (default: 42)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use (default: cuda if available, else cpu)')
    
    return parser.parse_args()

def train_epoch(model, dataloader, criterion, optimizer, device):
    """
    Train for one epoch
    
    Returns:
        Dictionary with training metrics
    """
    model.train()
    all_preds = []
    all_labels = []
    total_loss = 0.0
    
    pbar = tqdm(dataloader, desc='Training')
    for batch in pbar:
        features = batch['features'].to(device)
        labels = batch['label'].to(device)
        types = batch['type'].numpy()
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Collect predictions and labels
        preds = torch.softmax(outputs, dim=1)
        all_preds.append(preds.detach())
        all_labels.append(labels.detach())
        total_loss += loss.item()
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    # Calculate metrics
    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    metrics = calculate_metrics(all_labels, all_preds)
    metrics['loss'] = total_loss / len(dataloader)
    
    return metrics

def validate(model, dataloader, criterion, device):
    """
    Validate model
    
    Returns:
        Dictionary with validation metrics (both sample-level and ship-level)
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_mmsis = []
    all_types = []
    total_loss = 0.0
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Validation')
        for batch in pbar:
            features = batch['features'].to(device)
            labels = batch['label'].to(device)
            mmsis = batch['mmsi']
            types = batch['type'].numpy()
            
            # Forward pass
            outputs = model(features)
            loss = criterion(outputs, labels)
            
            # Collect predictions and labels
            preds = torch.softmax(outputs, dim=1)
            all_preds.append(preds)
            all_labels.append(labels)
            all_mmsis.extend(mmsis)
            all_types.extend(types)
            total_loss += loss.item()
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    # Calculate sample-level metrics
    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    sample_metrics = calculate_metrics(all_labels, all_preds)
    sample_metrics['loss'] = total_loss / len(dataloader)
    
    # Calculate ship-level metrics
    # Convert predictions to class indices
    pred_classes = np.argmax(all_preds.cpu().numpy(), axis=1)
    true_classes = np.argmax(all_labels.cpu().numpy(), axis=1)
    
    # Group predictions by MMSI and perform majority voting
    from collections import defaultdict
    ship_predictions = defaultdict(list)  # mmsi -> list of predicted classes
    ship_true_labels = {}  # mmsi -> true class
    
    for i, mmsi in enumerate(all_mmsis):
        ship_predictions[mmsi].append(pred_classes[i])
        if mmsi not in ship_true_labels:
            ship_true_labels[mmsi] = true_classes[i]
    
    # Perform majority voting for each ship
    ship_pred_classes = []
    ship_true_classes = []
    for mmsi in ship_predictions.keys():
        # Majority voting: find the most common predicted class
        preds_for_ship = ship_predictions[mmsi]
        ship_pred_class = max(set(preds_for_ship), key=preds_for_ship.count)
        ship_pred_classes.append(ship_pred_class)
        ship_true_classes.append(ship_true_labels[mmsi])
    
    # Calculate ship-level metrics
    ship_pred_classes = np.array(ship_pred_classes)
    ship_true_classes = np.array(ship_true_classes)
    ship_metrics = calculate_metrics(ship_true_classes, ship_pred_classes)
    
    return {
        'sample': sample_metrics,
        'ship': ship_metrics
    }

def main():
    args = parse_args()
    
    # Set random seed
    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.random_seed)
    
    print("=" * 60)
    print("LSTM Model Training for Ship Type Classification")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Data directory: {args.data_dir}")
    print(f"  Trajectory length: {args.trajectory_length}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Model: {args.model}")
    print(f"  hidden_size: {args.hidden_size}, num_layers: {args.num_layers}, bidirectional: {args.bidirectional}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning rate: {args.lr}")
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
        num_classes=args.num_classes,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        bidirectional=args.bidirectional
    )
    model = model.to(args.device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}\n")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Create save directory
    save_path = Path(args.save_dir) / args.save_folder
    save_path.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoints will be saved to: {save_path}\n")
    
    # Create training log file
    log_file = save_path / 'training_log.txt'
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("LSTM Model Training Log\n")
        f.write("=" * 80 + "\n")
        f.write(f"\nConfiguration:\n")
        f.write(f"  Data directory: {args.data_dir}\n")
        f.write(f"  Trajectory length: {args.trajectory_length}\n")
        f.write(f"  Batch size: {args.batch_size}\n")
        f.write(f"  Model: {args.model}\n")
        f.write(f"  hidden_size: {args.hidden_size}, num_layers: {args.num_layers}, bidirectional: {args.bidirectional}\n")
        f.write(f"  Epochs: {args.epochs}\n")
        f.write(f"  Learning rate: {args.lr}\n")
        f.write(f"  Device: {args.device}\n")
        f.write(f"  Save folder: {args.save_folder}\n")
        f.write("\n" + "=" * 80 + "\n")
        f.write("Training Progress\n")
        f.write("=" * 80 + "\n")
        f.write(f"{'Epoch':<8} {'Split':<6} {'Loss':<10} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1':<12}\n")
        f.write(f"{'Note: Test(S) = Test (Sample-level), Test(M) = Test (Ship-level)'}\n")
        f.write("-" * 80 + "\n")
    
    # Training loop
    best_test_acc_sample = 0.0  # Best test accuracy (sample-level)
    best_test_acc_ship = 0.0    # Best test accuracy (ship-level)
    best_epoch_sample = 0
    best_epoch_ship = 0
    
    print("=" * 60)
    print("Starting Training")
    print("=" * 60)
    
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-" * 60)
        
        # Train
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, args.device)
        
        # Validate
        test_metrics = validate(model, test_loader, criterion, args.device)
        test_sample_metrics = test_metrics['sample']
        test_ship_metrics = test_metrics['ship']
        
        # Print metrics
        print(f"\nTrain - Loss: {train_metrics['loss']:.4f}, "
              f"Acc: {train_metrics['accuracy']:.4f}, "
              f"Precision: {train_metrics['precision']:.4f}, "
              f"Recall: {train_metrics['recall']:.4f}, "
              f"F1: {train_metrics['f1']:.4f}")
        
        print(f"Test (Sample) - Loss: {test_sample_metrics['loss']:.4f}, "
              f"Acc: {test_sample_metrics['accuracy']:.4f}, "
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
                   f"{train_metrics['accuracy']:<12.4f} {train_metrics['precision']:<12.4f} "
                   f"{train_metrics['recall']:<12.4f} {train_metrics['f1']:<12.4f}\n")
            f.write(f"{'':<8} {'Test(S)':<6} {test_sample_metrics['loss']:<10.4f} "
                   f"{test_sample_metrics['accuracy']:<12.4f} {test_sample_metrics['precision']:<12.4f} "
                   f"{test_sample_metrics['recall']:<12.4f} {test_sample_metrics['f1']:<12.4f}\n")
            f.write(f"{'':<8} {'Test(M)':<6} {'':<10} "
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









