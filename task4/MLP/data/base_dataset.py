import numpy as np
from pathlib import Path
from torch.utils.data import Dataset
import random

class VoyageReportDataset(Dataset):
    """
    Voyage Report Dataset for Ship Type Classification
    
    Input: 10 features (SHIP_LENGTH, SHIP_BREADTH, SHIP_DEPTH, SHIP_GROSSTON, 
           SHIP_NETTON, SHIP_DWT, SHIP_ENGINE_POWER, SHIP_VICE_ENGINE_POWER, 
           SHIP_BOILER_POWER, SHIP_SPEED) + 10 masks
    Label: ship type (one-hot encoded, 7 classes: 1, 2, 3, 4, 5, 6, 9)
    """
    
    # Feature names in order
    FEATURE_NAMES = [
        'SHIP_LENGTH',
        'SHIP_BREADTH',
        'SHIP_DEPTH',
        'SHIP_GROSSTON',
        'SHIP_NETTON',
        'SHIP_DWT',
        'SHIP_ENGINE_POWER',
        'SHIP_VICE_ENGINE_POWER',
        'SHIP_BOILER_POWER',
        'SHIP_SPEED'
    ]
    
    def __init__(self, data_dir, mode='train', random_seed=42):
        """
        Initialize dataset
        
        Parameters:
            data_dir: Directory containing NPZ files
            mode: 'train' or 'test'
            random_seed: Random seed for reproducibility
        """
        self.data_dir = Path(data_dir)
        self.mode = mode
        self.random_seed = random_seed
        
        # Type mapping: [1, 2, 3, 4, 5, 6, 9] -> [0, 1, 2, 3, 4, 5, 6]
        self.type_to_idx = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 9: 6}
        self.idx_to_type = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 9}
        self.num_classes = 7
        
        # Load and process data
        self.samples = []
        self._load_data()
    
    def _load_data(self):
        """Load NPZ files and extract samples"""
        npz_files = sorted([f for f in self.data_dir.glob("*.npz")])
        
        print(f"Found {len(npz_files):,} NPZ files")
        
        # Load all valid samples
        valid_samples = []
        for npz_file in npz_files:
            try:
                data = np.load(npz_file, allow_pickle=True)
                
                # Check if TYPE exists and is valid
                if 'TYPE' not in data:
                    continue
                
                type_value = data['TYPE']
                if np.isnan(type_value):
                    continue
                
                type_value = int(type_value)
                if type_value not in self.type_to_idx:
                    continue
                
                # Extract features and masks
                features = []
                masks = []
                
                # Get the full mask array if available
                full_mask = data['mask'] if 'mask' in data else None
                
                # Map feature names to their positions in the full STATIC_PARAMS list
                # STATIC_PARAMS = [SHIP_MMSI, SHIP_LENGTH, SHIP_BREADTH, SHIP_DEPTH, SHIP_GROSSTON, 
                #                  SHIP_NETTON, SHIP_DWT, SHIP_ENGINE_POWER, SHIP_VICE_ENGINE_POWER, 
                #                  SHIP_BOILER_POWER, SHIP_SPEED, SHIP_TYPE_CODE, TYPE]
                feature_to_idx = {
                    'SHIP_LENGTH': 1,
                    'SHIP_BREADTH': 2,
                    'SHIP_DEPTH': 3,
                    'SHIP_GROSSTON': 4,
                    'SHIP_NETTON': 5,
                    'SHIP_DWT': 6,
                    'SHIP_ENGINE_POWER': 7,
                    'SHIP_VICE_ENGINE_POWER': 8,
                    'SHIP_BOILER_POWER': 9,
                    'SHIP_SPEED': 10
                }
                
                for feat_name in self.FEATURE_NAMES:
                    if feat_name in data:
                        feat_value = data[feat_name]
                        if np.isnan(feat_value):
                            features.append(0.0)  # Use 0 for missing values
                            # Get mask from full_mask array if available
                            if full_mask is not None and feat_name in feature_to_idx:
                                masks.append(int(full_mask[feature_to_idx[feat_name]]))
                            else:
                                masks.append(0)
                        else:
                            features.append(float(feat_value))
                            # Get mask from full_mask array if available
                            if full_mask is not None and feat_name in feature_to_idx:
                                masks.append(int(full_mask[feature_to_idx[feat_name]]))
                            else:
                                masks.append(1)
                    else:
                        features.append(0.0)
                        masks.append(0)
                
                valid_samples.append({
                    'features': np.array(features, dtype=np.float32),
                    'mask': np.array(masks, dtype=np.float32),
                    'type': type_value,
                    'mmsi': npz_file.stem
                })
                
            except Exception as e:
                continue
        
        print(f"Valid samples: {len(valid_samples):,}")
        
        # Split by MMSI (to avoid data leakage)
        train_samples, test_samples = self._split_by_mmsi(valid_samples)
        
        # Select samples based on mode
        if self.mode == 'train':
            self.samples = train_samples
        else:
            self.samples = test_samples
        
        print(f"{self.mode.capitalize()} samples: {len(self.samples):,}")
        
        # Print class distribution
        self._print_class_distribution()
    
    def _split_by_mmsi(self, samples):
        """Split samples by MMSI (80% train, 20% test)"""
        # Group samples by MMSI
        mmsi_to_samples = {}
        for sample in samples:
            mmsi = sample['mmsi']
            if mmsi not in mmsi_to_samples:
                mmsi_to_samples[mmsi] = []
            mmsi_to_samples[mmsi].append(sample)
        
        # Get unique MMSIs
        unique_mmsis = list(mmsi_to_samples.keys())
        
        # Set random seed for reproducibility
        random.seed(self.random_seed)
        random.shuffle(unique_mmsis)
        
        # Split: 80% train, 20% test
        split_idx = int(len(unique_mmsis) * 0.8)
        train_mmsis = set(unique_mmsis[:split_idx])
        test_mmsis = set(unique_mmsis[split_idx:])
        
        # Create train and test samples
        train_samples = []
        test_samples = []
        
        for sample in samples:
            if sample['mmsi'] in train_mmsis:
                train_samples.append(sample)
            else:
                test_samples.append(sample)
        
        return train_samples, test_samples
    
    def _print_class_distribution(self):
        """Print class distribution"""
        class_counts = {t: 0 for t in self.type_to_idx.keys()}
        for sample in self.samples:
            class_counts[sample['type']] += 1
        
        print(f"\nClass distribution ({self.mode}):")
        for type_val in sorted(class_counts.keys()):
            count = class_counts[type_val]
            percentage = count / len(self.samples) * 100 if len(self.samples) > 0 else 0
            print(f"  Type {type_val}: {count:,} ({percentage:.2f}%)")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Get features and mask
        features = sample['features']
        mask = sample['mask']
        
        # Concatenate features and mask: [features(10), mask(10)] = 20 dims
        input_vector = np.concatenate([features, mask], axis=0)
        
        # Get label (one-hot encoded)
        type_value = sample['type']
        type_idx = self.type_to_idx[type_value]
        label = np.zeros(self.num_classes, dtype=np.float32)
        label[type_idx] = 1.0
        
        return {
            'features': input_vector.astype(np.float32),
            'label': label,
            'type': type_value,
            'mmsi': sample['mmsi']
        }

