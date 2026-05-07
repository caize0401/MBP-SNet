import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import argparse
from pathlib import Path
import numpy as np
from tqdm import tqdm
import json
from collections import defaultdict

import sys
from pathlib import Path
# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))

from data.base_dataset import AISDataset
from models.base_model import create_model
from util.metrics import calculate_metrics
from util.prototype_utils import build_prototype_library, predict_with_prototypes

def parse_args():
    """
    Parse command line arguments
    """
    parser = argparse.ArgumentParser(description='Test TN (Triplet Network) Model for Ship Type Classification')
    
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
    
    # Other parameters
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use (default: cuda if available, else cpu)')
    
    return parser.parse_args()


def test(model, dataloader, prototype_library, device, num_prototypes=4, num_classes=7):
    """
    Test model using prototype library
    
    Returns:
        Dictionary with test metrics and detailed results
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_types = []
    all_mmsis = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Testing')
        for batch in pbar:
            features = batch['features']
            labels = batch['label']
            types = batch['type'].numpy()
            mmsis = batch['mmsi']
            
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
            all_types.extend(types)
            all_mmsis.extend(mmsis)
    
    # Calculate sample-level metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    sample_metrics = calculate_metrics(all_labels, all_preds)
    
    # Calculate ship-level metrics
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
        'sample_metrics': sample_metrics,
        'ship_metrics': ship_metrics,
        'predictions': all_preds.tolist(),
        'true_labels': all_labels.tolist(),
        'types': all_types,
        'mmsis': all_mmsis
    }


def main():
    args = parse_args()
    
    print("=" * 60)
    print("TN (Triplet Network) Model Testing for Ship Type Classification")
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
        model_name = checkpoint_args.get('model', 'TN')
        trajectory_length = checkpoint_args.get('trajectory_length', 512)
        num_features = checkpoint_args.get('num_features', 6)
        num_classes = checkpoint_args.get('num_classes', 7)
        num_branches = checkpoint_args.get('num_branches', 3)
        num_prototypes = checkpoint_args.get('num_prototypes', 4)
        prototype_dim = checkpoint_args.get('prototype_dim', 128)
        num_channels = checkpoint_args.get('num_channels', [64, 128, 256])
        dropout = checkpoint_args.get('dropout', 0.2)
        alpha = checkpoint_args.get('alpha', 0.5)
        random_seed = checkpoint_args.get('random_seed', 42)
    else:
        # Default values if args not in checkpoint
        model_name = 'TN'
        trajectory_length = args.trajectory_length
        num_features = 6
        num_classes = 7
        num_branches = 3
        num_prototypes = 4
        prototype_dim = 128
        num_channels = [64, 128, 256]
        dropout = 0.2
        alpha = 0.5
        random_seed = 42
    
    print(f"  Model: {model_name}")
    print(f"  Trajectory length: {trajectory_length}")
    print(f"  Number of branches: {num_branches}")
    print(f"  Number of prototypes: {num_prototypes}")
    print(f"  Prototype dimension: {prototype_dim}")
    print(f"  Epoch: {checkpoint.get('epoch', 'unknown')}\n")
    
    # Create datasets
    print("Loading datasets...")
    train_dataset = AISDataset(
        data_dir=args.data_dir,
        trajectory_length=trajectory_length,
        mode='train',
        random_seed=random_seed
    )
    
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
        num_branches=num_branches,
        num_prototypes=num_prototypes,
        prototype_dim=prototype_dim,
        num_channels=num_channels,
        dropout=dropout,
        alpha=alpha
    )
    model = model.to(args.device)
    
    # Load model weights
    model.load_state_dict(checkpoint['model_state_dict'])
    print("  Model weights loaded\n")
    
    # Get prototype library from checkpoint or build from training set
    if 'prototype_library' in checkpoint and checkpoint['prototype_library'] is not None:
        print("Loading prototype library from checkpoint...")
        prototype_library = {}
        for class_idx, prototypes in checkpoint['prototype_library'].items():
            if isinstance(prototypes, torch.Tensor):
                prototype_library[int(class_idx)] = prototypes
            else:
                prototype_library[int(class_idx)] = torch.tensor(prototypes, dtype=torch.float32)
        print(f"  Prototype library loaded: {len(prototype_library)} classes\n")
    else:
        print("Prototype library not found in checkpoint, building from training set...")
        prototype_library = build_prototype_library(
            model, train_dataset, args.device, num_prototypes, num_classes
        )
        print(f"  Prototype library built: {len(prototype_library)} classes\n")
    
    # Test
    print("=" * 60)
    print("Testing Model")
    print("=" * 60)
    
    results = test(model, test_loader, prototype_library, args.device, num_prototypes, num_classes)
    
    # Print results
    sample_metrics = results['sample_metrics']
    ship_metrics = results['ship_metrics']
    
    print("\n" + "=" * 60)
    print("Test Results")
    print("=" * 60)
    print("\nSample-level Metrics:")
    print(f"  Accuracy: {sample_metrics['accuracy']:.4f}")
    print(f"  Precision: {sample_metrics['precision']:.4f}")
    print(f"  Recall: {sample_metrics['recall']:.4f}")
    print(f"  F1 Score: {sample_metrics['f1']:.4f}")
    
    print("\nShip-level Metrics:")
    print(f"  Accuracy: {ship_metrics['accuracy']:.4f}")
    print(f"  Precision: {ship_metrics['precision']:.4f}")
    print(f"  Recall: {ship_metrics['recall']:.4f}")
    print(f"  F1 Score: {ship_metrics['f1']:.4f}")
    
    print("\nPer-Class Metrics (Sample-level):")
    type_names = ['Type 1xx', 'Type 2xx', 'Type 3xx', 'Type 4xx', 'Type 5xx', 'Type 6xx', 'Type 9xx']
    for i, type_name in enumerate(type_names):
        if i < len(sample_metrics['precision_per_class']):
            print(f"  {type_name}: "
                  f"Precision={sample_metrics['precision_per_class'][i]:.4f}, "
                  f"Recall={sample_metrics['recall_per_class'][i]:.4f}, "
                  f"F1={sample_metrics['f1_per_class'][i]:.4f}, "
                  f"Support={int(sample_metrics['support'][i])}")
    
    # Save results
    save_folder_name = checkpoint_path.parent.name
    results_dir = Path('results') / save_folder_name
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Save metrics
    metrics_file = results_dir / 'test_metrics.json'
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump({
            'sample_level': {
                'accuracy': float(sample_metrics['accuracy']),
                'precision': float(sample_metrics['precision']),
                'recall': float(sample_metrics['recall']),
                'f1': float(sample_metrics['f1']),
                'precision_per_class': sample_metrics['precision_per_class'].tolist(),
                'recall_per_class': sample_metrics['recall_per_class'].tolist(),
                'f1_per_class': sample_metrics['f1_per_class'].tolist(),
                'support': sample_metrics['support'].tolist()
            },
            'ship_level': {
                'accuracy': float(ship_metrics['accuracy']),
                'precision': float(ship_metrics['precision']),
                'recall': float(ship_metrics['recall']),
                'f1': float(ship_metrics['f1']),
                'precision_per_class': ship_metrics['precision_per_class'].tolist(),
                'recall_per_class': ship_metrics['recall_per_class'].tolist(),
                'f1_per_class': ship_metrics['f1_per_class'].tolist(),
                'support': ship_metrics['support'].tolist()
            }
        }, f, indent=2)
    
    print(f"\nResults saved to: {results_dir}")
    print("=" * 60 + "\n")


if __name__ == '__main__':
    main()

