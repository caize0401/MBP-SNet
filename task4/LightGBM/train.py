import argparse
from pathlib import Path
import sys
import numpy as np
import json
from collections import defaultdict

# Add current directory to path for imports
if str(Path(__file__).parent) not in sys.path:
    sys.path.append(str(Path(__file__).parent))

from data.base_dataset import VoyageReportDataset
from models.base_model import create_model
from util.metrics import calculate_metrics

def parse_args():
    """
    Parse command line arguments
    """
    parser = argparse.ArgumentParser(description='Train LightGBM Model for Ship Type Classification')
    
    # Data parameters
    parser.add_argument('--data_dir', type=str, 
                       default=r'E:\AIS\task1_1\voyage_report_npz',
                       help='Directory containing NPZ files')
    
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
        ship_predictions[mmsi].append(int(y_pred[i]))
        if mmsi not in ship_true_labels:
            ship_true_labels[mmsi] = int(y_true[i])
    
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
    
    # Set random seed
    np.random.seed(args.random_seed)
    
    print("=" * 60)
    print("LightGBM Model Training for Ship Type Classification")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Data directory: {args.data_dir}")
    print(f"  Model: {args.model}")
    print(f"  Number of classes: {args.num_classes}")
    print(f"  Number of leaves: {args.num_leaves}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Number of boosting rounds: {args.num_boost_round}")
    print(f"  Device type: {args.device_type}")
    print(f"  Save folder: {args.save_folder}\n")
    
    # Create datasets
    print("Loading datasets...")
    train_dataset = VoyageReportDataset(
        data_dir=args.data_dir,
        mode='train',
        random_seed=args.random_seed
    )
    
    test_dataset = VoyageReportDataset(
        data_dir=args.data_dir,
        mode='test',
        random_seed=args.random_seed
    )
    
    # Get all data as numpy arrays
    print("\nExtracting features and labels...")
    X_train, y_train, train_mmsis = train_dataset.get_all_data()
    X_test, y_test, test_mmsis = test_dataset.get_all_data()
    
    print(f"  Training samples: {len(X_train):,}")
    print(f"  Test samples: {len(X_test):,}")
    print(f"  Feature dimension: {X_train.shape[1]}")
    
    # Create model
    print(f"\nCreating model: {args.model}...")
    model = create_model(
        model_name=args.model,
        num_classes=args.num_classes,
        num_leaves=args.num_leaves,
        learning_rate=args.learning_rate,
        feature_fraction=args.feature_fraction,
        bagging_fraction=args.bagging_fraction,
        bagging_freq=args.bagging_freq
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
        f.write(f"  Model: {args.model}\n")
        f.write(f"  Number of classes: {args.num_classes}\n")
        f.write(f"  Number of leaves: {args.num_leaves}\n")
        f.write(f"  Learning rate: {args.learning_rate}\n")
        f.write(f"  Number of boosting rounds: {args.num_boost_round}\n")
        f.write(f"  Device type: {args.device_type}\n")
        f.write(f"  Save folder: {args.save_folder}\n")
        f.write("\n" + "=" * 80 + "\n")
        f.write("Training Progress\n")
        f.write("=" * 80 + "\n")
        f.write(f"{'Split':<6} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1':<12}\n")
        f.write(f"{'Note: Test(S) = Test (Sample-level), Test(M) = Test (Ship-level)'}\n")
        f.write("-" * 80 + "\n")
    
    # Train model (use test set as validation set)
    print("=" * 60)
    print("Starting Training")
    print("=" * 60)
    
    print("\nTraining LightGBM model...")
    model.train(
        X_train, y_train,
        X_val=X_test, y_val=y_test,
        num_boost_round=args.num_boost_round,
        early_stopping_rounds=args.early_stopping_rounds,
        device_type=args.device_type,
        log_evaluation_period=10
    )
    
    # Predictions
    print("\nEvaluating model...")
    
    # Train predictions
    train_pred_probs = model.predict(X_train)
    train_pred_classes = model.predict_classes(X_train)
    
    # Test predictions
    test_pred_probs = model.predict(X_test)
    test_pred_classes = model.predict_classes(X_test)
    
    # Calculate metrics
    train_metrics = calculate_metrics(y_train, train_pred_probs)
    test_sample_metrics = calculate_metrics(y_test, test_pred_probs)
    test_ship_metrics = calculate_ship_level_metrics(y_test, test_pred_classes, test_mmsis)
    
    # Calculate per-class accuracy for test set
    # For each class, accuracy = recall (proportion of class samples correctly classified)
    test_per_class_accuracy = test_sample_metrics['recall_per_class']
    
    # Calculate class distribution in test set
    test_class_counts = np.bincount(y_test, minlength=args.num_classes)
    test_total_samples = len(y_test)
    test_class_percentages = test_class_counts / test_total_samples * 100
    
    # Type mapping: [0, 1, 2, 3, 4, 5, 6] -> [1, 2, 3, 4, 5, 6, 9]
    idx_to_type = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 9}
    
    # Print metrics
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
    
    # Print per-class metrics
    print(f"\nPer-Class Metrics (Test Set):")
    print(f"{'Class':<8} {'Count':<10} {'Percentage':<12} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1':<12}")
    print("-" * 80)
    for i in range(args.num_classes):
        class_type = idx_to_type[i]
        count = int(test_class_counts[i])
        percentage = test_class_percentages[i]
        acc = test_per_class_accuracy[i]
        prec = test_sample_metrics['precision_per_class'][i]
        rec = test_sample_metrics['recall_per_class'][i]
        f1 = test_sample_metrics['f1_per_class'][i]
        print(f"Type {class_type:<5} {count:<10,} {percentage:<12.2f}% {acc:<12.4f} {prec:<12.4f} {rec:<12.4f} {f1:<12.4f}")
    
    # Save model
    model_path = save_path / 'best_model.txt'
    model.save_model(str(model_path))
    print(f"\n  [*] Model saved: {model_path}")
    
    # Write metrics to log file
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(f"{'Train':<6} {train_metrics['accuracy']:<12.4f} {train_metrics['precision']:<12.4f} "
               f"{train_metrics['recall']:<12.4f} {train_metrics['f1']:<12.4f}\n")
        f.write(f"{'Test(S)':<6} {test_sample_metrics['accuracy']:<12.4f} {test_sample_metrics['precision']:<12.4f} "
               f"{test_sample_metrics['recall']:<12.4f} {test_sample_metrics['f1']:<12.4f}\n")
        f.write(f"{'Test(M)':<6} {test_ship_metrics['accuracy']:<12.4f} {test_ship_metrics['precision']:<12.4f} "
               f"{test_ship_metrics['recall']:<12.4f} {test_ship_metrics['f1']:<12.4f}\n")
        f.write("-" * 80 + "\n")
        
        # Write per-class metrics
        f.write("\n" + "=" * 80 + "\n")
        f.write("Per-Class Metrics (Test Set)\n")
        f.write("=" * 80 + "\n")
        f.write(f"{'Class':<8} {'Count':<10} {'Percentage':<12} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1':<12}\n")
        f.write("-" * 80 + "\n")
        for i in range(args.num_classes):
            class_type = idx_to_type[i]
            count = int(test_class_counts[i])
            percentage = test_class_percentages[i]
            acc = test_per_class_accuracy[i]
            prec = test_sample_metrics['precision_per_class'][i]
            rec = test_sample_metrics['recall_per_class'][i]
            f1_score = test_sample_metrics['f1_per_class'][i]
            f.write(f"Type {class_type:<5} {count:<10,} {percentage:<12.2f}% {acc:<12.4f} {prec:<12.4f} {rec:<12.4f} {f1_score:<12.4f}\n")
        f.write("-" * 80 + "\n")
    
    # Write final summary to log file
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write("\n" + "=" * 80 + "\n")
        f.write("Training Summary\n")
        f.write("=" * 80 + "\n")
        f.write(f"Best test accuracy (sample-level): {test_sample_metrics['accuracy']:.4f}\n")
        f.write(f"Best test accuracy (ship-level): {test_ship_metrics['accuracy']:.4f}\n")
        f.write(f"Model saved to: {model_path}\n")
        f.write("=" * 80 + "\n")
    
    print("\n" + "=" * 60)
    print("Training Completed!")
    print("=" * 60)
    print(f"Best test accuracy (sample-level): {test_sample_metrics['accuracy']:.4f}")
    print(f"Best test accuracy (ship-level): {test_ship_metrics['accuracy']:.4f}")
    print(f"Model saved to: {model_path}")
    print(f"Training log saved to: {log_file}")
    print("=" * 60 + "\n")

if __name__ == '__main__':
    main()
