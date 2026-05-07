import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import argparse
from pathlib import Path
import numpy as np
from tqdm import tqdm
import json

import sys
from pathlib import Path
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
    parser = argparse.ArgumentParser(description='Test Multi-scale TCN Model for Ship Type Classification')
    
    # Model checkpoint
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint (.pth file)')
    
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
    
    # Multi-scale TCN specific parameters (for model creation if not in checkpoint)
    parser.add_argument('--num_branches', type=int, default=3,
                       help='Number of parallel TCN branches (default: 3, range: 1-5)')
    parser.add_argument('--num_channels', type=int, nargs='+', default=[64, 128, 256],
                       help='List of channel sizes for each TCN layer (default: [64, 128, 256])')
    parser.add_argument('--dropout', type=float, default=0.2,
                       help='Dropout rate (default: 0.2)')
    
    # Other parameters
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use (default: cuda if available, else cpu)')
    
    return parser.parse_args()

def test(model, dataloader, criterion, device):
    """
    Test model
    
    Returns:
        Dictionary with test metrics and detailed results
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_types = []
    all_mmsis = []
    total_loss = 0.0
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Testing')
        for batch in pbar:
            features = batch['features'].to(device)
            labels = batch['label'].to(device)
            types = batch['type'].numpy()
            mmsis = batch['mmsi']
            
            # Forward pass
            outputs = model(features)
            loss = criterion(outputs, labels)
            
            # Collect predictions and labels
            preds = torch.softmax(outputs, dim=1)
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_types.extend(types)
            all_mmsis.extend(mmsis)
            total_loss += loss.item()
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    # Concatenate all results
    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    
    # Calculate metrics
    metrics = calculate_metrics(all_labels, all_preds)
    metrics['loss'] = total_loss / len(dataloader)
    
    # Get predicted classes
    pred_classes = np.argmax(all_preds.numpy(), axis=1)
    true_classes = np.argmax(all_labels.numpy(), axis=1)
    
    return {
        'metrics': metrics,
        'predictions': pred_classes.tolist(),
        'true_labels': true_classes.tolist(),
        'types': all_types,
        'mmsis': all_mmsis
    }

def main():
    args = parse_args()
    
    print("=" * 60)
    print("Multi-scale TCN Model Testing for Ship Type Classification")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Data directory: {args.data_dir}")
    print(f"  Trajectory length: {args.trajectory_length}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Device: {args.device}\n")
    
    # Load checkpoint
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found: {args.checkpoint}")
        return
    
    print("Loading checkpoint...")
    checkpoint = torch.load(checkpoint_path, map_location=args.device)
    
    # Get model arguments from checkpoint
    if 'args' in checkpoint:
        checkpoint_args = checkpoint['args']
        model_name = checkpoint_args.get('model', 'TCN')
        trajectory_length = checkpoint_args.get('trajectory_length', 512)
        num_features = checkpoint_args.get('num_features', 6)
        num_classes = checkpoint_args.get('num_classes', 7)
        random_seed = checkpoint_args.get('random_seed', 42)
        num_channels = checkpoint_args.get('num_channels', [64, 128, 256])
        num_branches = checkpoint_args.get('num_branches', 3)
        dropout = checkpoint_args.get('dropout', 0.2)
    else:
        # Default values if args not in checkpoint
        model_name = 'TCN_multi_scale'
        trajectory_length = args.trajectory_length
        num_features = 6
        num_classes = 7
        random_seed = 42
        num_channels = [64, 128, 256]
        num_branches = 3
        dropout = 0.2
    
    print(f"  Model: {model_name}")
    print(f"  Trajectory length: {trajectory_length}")
    print(f"  Number of branches: {num_branches}")
    print(f"  Epoch: {checkpoint.get('epoch', 'unknown')}\n")
    
    # Create test dataset
    print("Loading test dataset...")
    test_dataset = AISDataset(
        data_dir=args.data_dir,
        trajectory_length=trajectory_length,
        mode='test',
        random_seed=random_seed
    )
    
    # Create data loader
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if args.device == 'cuda' else False
    )
    
    # Create model
    print(f"\nCreating model: {model_name}...")
    model = create_model(
        model_name=model_name,
        trajectory_length=trajectory_length,
        num_features=num_features,
        num_classes=num_classes,
        num_branches=num_branches,
        num_channels=num_channels,
        dropout=dropout
    )
    model = model.to(args.device)
    
    # Load model weights
    model.load_state_dict(checkpoint['model_state_dict'])
    print("  Model weights loaded\n")
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Test
    print("=" * 60)
    print("Testing Model")
    print("=" * 60)
    
    results = test(model, test_loader, criterion, args.device)
    
    # Print results
    metrics = results['metrics']
    print("\n" + "=" * 60)
    print("Test Results")
    print("=" * 60)
    print(f"\nLoss: {metrics['loss']:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1 Score: {metrics['f1']:.4f}")
    
    print("\nPer-Class Metrics:")
    type_names = ['Type 1xx', 'Type 2xx', 'Type 3xx', 'Type 4xx', 'Type 5xx', 'Type 6xx', 'Type 9xx']
    for i, type_name in enumerate(type_names):
        if i < len(metrics['precision_per_class']):
            print(f"  {type_name}: "
                  f"Precision={metrics['precision_per_class'][i]:.4f}, "
                  f"Recall={metrics['recall_per_class'][i]:.4f}, "
                  f"F1={metrics['f1_per_class'][i]:.4f}, "
                  f"Support={int(metrics['support'][i])}")
    
    # Save results
    save_folder_name = checkpoint_path.parent.name
    results_dir = Path('results') / save_folder_name
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Save metrics
    metrics_file = results_dir / 'test_metrics.json'
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump({
            'loss': float(metrics['loss']),
            'accuracy': float(metrics['accuracy']),
            'precision': float(metrics['precision']),
            'recall': float(metrics['recall']),
            'f1': float(metrics['f1']),
            'precision_per_class': metrics['precision_per_class'].tolist(),
            'recall_per_class': metrics['recall_per_class'].tolist(),
            'f1_per_class': metrics['f1_per_class'].tolist(),
            'support': metrics['support'].tolist()
        }, f, indent=2)
    
    print(f"\nResults saved to: {results_dir}")
    print("=" * 60 + "\n")

if __name__ == '__main__':
    main()




