import argparse
from pathlib import Path
import sys
import numpy as np
import json
from collections import defaultdict

# Add current directory to path for imports
if str(Path(__file__).parent) not in sys.path:
    sys.path.append(str(Path(__file__).parent))

from data.base_dataset import LightGBMDataset
from models.base_model import create_model
from util.metrics import calculate_metrics

def parse_args():
    """
    Parse command line arguments
    """
    parser = argparse.ArgumentParser(description='Test LightGBM Model for Ship Type Classification')
    
    # Model checkpoint
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint (.txt file)')
    
    # Data parameters
    parser.add_argument('--data_dir', type=str,
                       default=r'F:\Datasets\AIS_data\data_MMSI_match\tb_npz_normalized',
                       help='Directory containing NPZ files')
    parser.add_argument('--trajectory_length', type=int, default=512,
                       help='Length of trajectory sequence (default: 512)')
    
    # Other parameters
    parser.add_argument('--random_seed', type=int, default=42,
                       help='Random seed (default: 42)')
    
    return parser.parse_args()

def calculate_ship_level_metrics(y_true, y_pred, mmsis):
    """
    Calculate ship-level metrics using majority voting
    """
    ship_predictions = defaultdict(list)
    ship_true_labels = {}
    
    for i, mmsi in enumerate(mmsis):
        ship_predictions[mmsi].append(y_pred[i])
        if mmsi not in ship_true_labels:
            ship_true_labels[mmsi] = y_true[i]
    
    ship_pred_classes = []
    ship_true_classes = []
    for mmsi in ship_predictions.keys():
        preds_for_ship = ship_predictions[mmsi]
        ship_pred_class = max(set(preds_for_ship), key=preds_for_ship.count)
        ship_pred_classes.append(ship_pred_class)
        ship_true_classes.append(ship_true_labels[mmsi])
    
    ship_pred_classes = np.array(ship_pred_classes)
    ship_true_classes = np.array(ship_true_classes)
    ship_metrics = calculate_metrics(ship_true_classes, ship_pred_classes)
    
    return ship_metrics

def main():
    args = parse_args()
    
    print("=" * 60)
    print("LightGBM Model Testing for Ship Type Classification")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Data directory: {args.data_dir}")
    print(f"  Trajectory length: {args.trajectory_length}\n")
    
    # Load checkpoint
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found: {args.checkpoint}")
        return
    
    # Load results.json to get model parameters
    results_file = checkpoint_path.parent / 'results.json'
    if results_file.exists():
        with open(results_file, 'r', encoding='utf-8') as f:
            results = json.load(f)
            model_args = results.get('args', {})
    else:
        model_args = {}
    
    print("Loading model...")
    model = create_model(
        model_name=model_args.get('model', 'LightGBM'),
        num_classes=model_args.get('num_classes', 7),
        num_leaves=model_args.get('num_leaves', 31),
        learning_rate=model_args.get('learning_rate', 0.05),
        feature_fraction=model_args.get('feature_fraction', 0.9),
        bagging_fraction=model_args.get('bagging_fraction', 0.8),
        bagging_freq=model_args.get('bagging_freq', 5)
    )
    
    model.load_model(str(checkpoint_path))
    print("  Model loaded\n")
    
    # Create test dataset
    print("Loading test dataset...")
    test_dataset = LightGBMDataset(
        data_dir=args.data_dir,
        trajectory_length=model_args.get('trajectory_length', args.trajectory_length),
        mode='test',
        random_seed=model_args.get('random_seed', args.random_seed)
    )
    
    # Extract all data
    print("Extracting features...")
    X_test, y_test = test_dataset.get_all_data()
    test_mmsis = [test_dataset.samples[i]['mmsi'] for i in range(len(test_dataset))]
    
    print(f"Test set: {X_test.shape[0]:,} samples, {X_test.shape[1]} features\n")
    
    # Test
    print("=" * 60)
    print("Testing Model")
    print("=" * 60)
    
    test_pred = model.predict_classes(X_test)
    
    # Calculate sample-level metrics
    test_sample_metrics = calculate_metrics(y_test, test_pred)
    
    # Calculate ship-level metrics
    test_ship_metrics = calculate_ship_level_metrics(y_test, test_pred, test_mmsis)
    
    # Print results
    print("\n" + "=" * 60)
    print("Test Results")
    print("=" * 60)
    print(f"\nTest (Sample-level):")
    print(f"  Accuracy: {test_sample_metrics['accuracy']:.4f}")
    print(f"  Precision: {test_sample_metrics['precision']:.4f}")
    print(f"  Recall: {test_sample_metrics['recall']:.4f}")
    print(f"  F1 Score: {test_sample_metrics['f1']:.4f}")
    
    print(f"\nTest (Ship-level):")
    print(f"  Accuracy: {test_ship_metrics['accuracy']:.4f}")
    print(f"  Precision: {test_ship_metrics['precision']:.4f}")
    print(f"  Recall: {test_ship_metrics['recall']:.4f}")
    print(f"  F1 Score: {test_ship_metrics['f1']:.4f}")
    
    print("\nPer-Class Metrics (Sample-level):")
    type_names = ['Type 1xx', 'Type 2xx', 'Type 3xx', 'Type 4xx', 'Type 5xx', 'Type 6xx', 'Type 9xx']
    for i, type_name in enumerate(type_names):
        if i < len(test_sample_metrics['precision_per_class']):
            print(f"  {type_name}: "
                  f"Precision={test_sample_metrics['precision_per_class'][i]:.4f}, "
                  f"Recall={test_sample_metrics['recall_per_class'][i]:.4f}, "
                  f"F1={test_sample_metrics['f1_per_class'][i]:.4f}, "
                  f"Support={int(test_sample_metrics['support'][i])}")
    
    # Save results
    save_folder_name = checkpoint_path.parent.name
    results_dir = Path('results') / save_folder_name
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Save metrics
    metrics_file = results_dir / 'test_metrics.json'
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump({
            'sample_level': {
                'accuracy': float(test_sample_metrics['accuracy']),
                'precision': float(test_sample_metrics['precision']),
                'recall': float(test_sample_metrics['recall']),
                'f1': float(test_sample_metrics['f1']),
                'precision_per_class': test_sample_metrics['precision_per_class'].tolist(),
                'recall_per_class': test_sample_metrics['recall_per_class'].tolist(),
                'f1_per_class': test_sample_metrics['f1_per_class'].tolist(),
                'support': test_sample_metrics['support'].tolist()
            },
            'ship_level': {
                'accuracy': float(test_ship_metrics['accuracy']),
                'precision': float(test_ship_metrics['precision']),
                'recall': float(test_ship_metrics['recall']),
                'f1': float(test_ship_metrics['f1']),
                'precision_per_class': test_ship_metrics['precision_per_class'].tolist(),
                'recall_per_class': test_ship_metrics['recall_per_class'].tolist(),
                'f1_per_class': test_ship_metrics['f1_per_class'].tolist(),
                'support': test_ship_metrics['support'].tolist()
            }
        }, f, indent=2)
    
    print(f"\nResults saved to: {results_dir}")
    print("=" * 60 + "\n")

if __name__ == '__main__':
    main()








