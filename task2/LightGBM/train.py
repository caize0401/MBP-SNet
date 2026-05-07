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
    parser = argparse.ArgumentParser(description='Train LightGBM Model for Ship Type Classification')
    
    # Data parameters
    parser.add_argument('--data_dir', type=str, 
                       default=r'F:\Datasets\AIS_data\data_MMSI_match\tb_npz_normalized',
                       help='Directory containing NPZ files')
    parser.add_argument('--trajectory_length', type=int, default=512,
                       help='Length of trajectory sequence (default: 512)')
    
    # Model parameters
    parser.add_argument('--model', type=str, default='LightGBM',
                       help='Model name (default: LightGBM)')
    parser.add_argument('--num_classes', type=int, default=7,
                       help='Number of classes (default: 7)')
    
    # LightGBM parameters
    parser.add_argument('--num_leaves', type=int, default=31,
                       help='Number of leaves (default: 31)')
    parser.add_argument('--learning_rate', type=float, default=0.05,
                       help='Learning rate (default: 0.05)')
    parser.add_argument('--feature_fraction', type=float, default=0.9,
                       help='Feature fraction (default: 0.9)')
    parser.add_argument('--bagging_fraction', type=float, default=0.8,
                       help='Bagging fraction (default: 0.8)')
    parser.add_argument('--bagging_freq', type=int, default=5,
                       help='Bagging frequency (default: 5)')
    parser.add_argument('--num_boost_round', type=int, default=100,
                       help='Number of boosting rounds (default: 100)')
    parser.add_argument('--early_stopping_rounds', type=int, default=10,
                       help='Early stopping rounds (default: 10)')
    parser.add_argument('--device_type', type=str, default='cpu',
                       choices=['cpu', 'gpu'],
                       help='Device type: cpu or gpu (default: cpu)')
    
    # Save parameters
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                       help='Directory to save checkpoints (default: checkpoints)')
    parser.add_argument('--save_folder', type=str, default='LightGBM_model',
                       help='Folder name for saving checkpoints (default: LightGBM_model)')
    
    # Other parameters
    parser.add_argument('--random_seed', type=int, default=42,
                       help='Random seed (default: 42)')
    
    return parser.parse_args()

def calculate_ship_level_metrics(y_true, y_pred, mmsis):
    """
    Calculate ship-level metrics using majority voting
    
    Parameters:
        y_true: True labels (n_samples,)
        y_pred: Predicted labels (n_samples,)
        mmsis: MMSI for each sample (n_samples,)
    
    Returns:
        Dictionary with ship-level metrics
    """
    # Group predictions by MMSI
    ship_predictions = defaultdict(list)  # mmsi -> list of predicted classes
    ship_true_labels = {}  # mmsi -> true class
    
    for i, mmsi in enumerate(mmsis):
        ship_predictions[mmsi].append(y_pred[i])
        if mmsi not in ship_true_labels:
            ship_true_labels[mmsi] = y_true[i]
    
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
    
    return ship_metrics

def main():
    args = parse_args()
    
    print("=" * 60)
    print("LightGBM Model Training for Ship Type Classification")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Data directory: {args.data_dir}")
    print(f"  Trajectory length: {args.trajectory_length}")
    print(f"  Model: {args.model}")
    print(f"  num_leaves: {args.num_leaves}, learning_rate: {args.learning_rate}")
    print(f"  num_boost_round: {args.num_boost_round}")
    print(f"  Device type: {args.device_type}")
    print(f"  Save folder: {args.save_folder}\n")
    
    # Create datasets
    print("Loading datasets...")
    train_dataset = LightGBMDataset(
        data_dir=args.data_dir,
        trajectory_length=args.trajectory_length,
        mode='train',
        random_seed=args.random_seed
    )
    
    test_dataset = LightGBMDataset(
        data_dir=args.data_dir,
        trajectory_length=args.trajectory_length,
        mode='test',
        random_seed=args.random_seed
    )
    
    # Extract all data
    print("\nExtracting features from training set...")
    X_train_full, y_train_full = train_dataset.get_all_data()
    train_mmsis = [train_dataset.samples[i]['mmsi'] for i in range(len(train_dataset))]
    
    print("Extracting features from test set...")
    X_test, y_test = test_dataset.get_all_data()
    test_mmsis = [test_dataset.samples[i]['mmsi'] for i in range(len(test_dataset))]
    
    print(f"\nTraining set: {X_train_full.shape[0]:,} samples, {X_train_full.shape[1]} features")
    print(f"Test set: {X_test.shape[0]:,} samples, {X_test.shape[1]} features")
    
    # Use test set as validation set (consistent with CNN project)
    X_train, y_train = X_train_full, y_train_full
    X_val, y_val = X_test, y_test
    
    # Create model
    print(f"\nCreating model: {args.model}...")
    model = create_model(
        model_name=args.model,
        num_classes=args.num_classes,
        num_leaves=args.num_leaves,
        learning_rate=args.learning_rate,
        feature_fraction=args.feature_fraction,
        bagging_fraction=args.bagging_fraction,
        bagging_freq=args.bagging_freq,
        device_type=args.device_type
    )
    
    # Create save directory
    save_path = Path(args.save_dir) / args.save_folder
    save_path.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoints will be saved to: {save_path}\n")
    
    # Create training log file
    log_file = save_path / 'training_log.txt'
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("LightGBM Model Training Log\n")
        f.write("=" * 80 + "\n")
        f.write(f"\nConfiguration:\n")
        f.write(f"  Data directory: {args.data_dir}\n")
        f.write(f"  Trajectory length: {args.trajectory_length}\n")
        f.write(f"  Model: {args.model}\n")
        f.write(f"  num_leaves: {args.num_leaves}, learning_rate: {args.learning_rate}\n")
        f.write(f"  num_boost_round: {args.num_boost_round}\n")
        f.write(f"  Save folder: {args.save_folder}\n")
        f.write("\n" + "=" * 80 + "\n")
        f.write("Training Progress\n")
        f.write("=" * 80 + "\n")
    
    # Train model
    print("=" * 60)
    print("Starting Training")
    print("=" * 60)
    
    model.train(
        X_train, y_train,
        X_val=X_val, y_val=y_val,
        num_boost_round=args.num_boost_round,
        early_stopping_rounds=args.early_stopping_rounds,
        log_evaluation_period=10
    )
    
    # Evaluate on training set
    print("\nEvaluating on training set...")
    train_pred = model.predict_classes(X_train)
    train_metrics = calculate_metrics(y_train, train_pred)
    
    # Evaluate on test set (used as validation set during training)
    print("Evaluating on test set (sample-level)...")
    test_pred = model.predict_classes(X_test)
    test_sample_metrics = calculate_metrics(y_test, test_pred)
    
    # Evaluate on test set (ship-level)
    print("Evaluating on test set (ship-level)...")
    test_ship_metrics = calculate_ship_level_metrics(y_test, test_pred, test_mmsis)
    
    # Print results
    print("\n" + "=" * 60)
    print("Training Results")
    print("=" * 60)
    print(f"\nTrain - Acc: {train_metrics['accuracy']:.4f}, "
          f"Precision: {train_metrics['precision']:.4f}, "
          f"Recall: {train_metrics['recall']:.4f}, "
          f"F1: {train_metrics['f1']:.4f}")
    
    print(f"Test (Sample) - Acc: {test_sample_metrics['accuracy']:.4f}, "
          f"Precision: {test_sample_metrics['precision']:.4f}, "
          f"Recall: {test_sample_metrics['recall']:.4f}, "
          f"F1: {test_sample_metrics['f1']:.4f}")
    
    print(f"Test (Ship)   - Acc: {test_ship_metrics['accuracy']:.4f}, "
          f"Precision: {test_ship_metrics['precision']:.4f}, "
          f"Recall: {test_ship_metrics['recall']:.4f}, "
          f"F1: {test_ship_metrics['f1']:.4f}")
    
    # Save model
    model_path = save_path / 'model.txt'
    model.save_model(str(model_path))
    print(f"\nModel saved to: {model_path}")
    
    # Save results
    results = {
        'train_metrics': {
            'accuracy': float(train_metrics['accuracy']),
            'precision': float(train_metrics['precision']),
            'recall': float(train_metrics['recall']),
            'f1': float(train_metrics['f1'])
        },
        'test_sample_metrics': {
            'accuracy': float(test_sample_metrics['accuracy']),
            'precision': float(test_sample_metrics['precision']),
            'recall': float(test_sample_metrics['recall']),
            'f1': float(test_sample_metrics['f1'])
        },
        'test_ship_metrics': {
            'accuracy': float(test_ship_metrics['accuracy']),
            'precision': float(test_ship_metrics['precision']),
            'recall': float(test_ship_metrics['recall']),
            'f1': float(test_ship_metrics['f1'])
        },
        'args': vars(args)
    }
    
    results_file = save_path / 'results.json'
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    
    # Write to log file
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(f"\nTraining Results:\n")
        f.write(f"Train - Acc: {train_metrics['accuracy']:.4f}, "
                f"Precision: {train_metrics['precision']:.4f}, "
                f"Recall: {train_metrics['recall']:.4f}, "
                f"F1: {train_metrics['f1']:.4f}\n")
        f.write(f"Test (Sample) - Acc: {test_sample_metrics['accuracy']:.4f}, "
                f"Precision: {test_sample_metrics['precision']:.4f}, "
                f"Recall: {test_sample_metrics['recall']:.4f}, "
                f"F1: {test_sample_metrics['f1']:.4f}\n")
        f.write(f"Test (Ship)   - Acc: {test_ship_metrics['accuracy']:.4f}, "
                f"Precision: {test_ship_metrics['precision']:.4f}, "
                f"Recall: {test_ship_metrics['recall']:.4f}, "
                f"F1: {test_ship_metrics['f1']:.4f}\n")
        f.write("=" * 80 + "\n")
    
    print(f"\nResults saved to: {results_file}")
    print(f"Training log saved to: {log_file}")
    print("=" * 60 + "\n")

if __name__ == '__main__':
    main()

