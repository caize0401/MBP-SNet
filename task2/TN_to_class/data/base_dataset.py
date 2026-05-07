import numpy as np
from pathlib import Path
from torch.utils.data import Dataset
from collections import defaultdict
import random

class AISDataset(Dataset):
    """
    AIS Trajectory Dataset for Ship Type Classification
    
    Features: longitude, latitude, sog, cog_sin, cog_cos, Time_interval_soft_handover_norm
    Label: ship type (one-hot encoded, 7 classes: 1, 2, 3, 4, 5, 6, 9)
    """
    
    def __init__(self, data_dir, trajectory_length=512, mode='train', random_seed=42):
        """
        Initialize dataset
        
        Parameters:
            data_dir: Directory containing NPZ files
            trajectory_length: Length of trajectory sequence (default: 512)
            mode: 'train' or 'test'
            random_seed: Random seed for reproducibility
        """
        self.data_dir = Path(data_dir)
        self.trajectory_length = trajectory_length
        self.mode = mode
        self.random_seed = random_seed
        
        # Type mapping: [1, 2, 3, 4, 5, 6, 9] -> [0, 1, 2, 3, 4, 5, 6]
        self.type_to_idx = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 9: 6}
        self.num_classes = 7
        
        # Load and process data
        self.samples = []
        self._load_data()
    
    def _load_data(self):
        """
        Load NPZ files and extract samples using sliding window
        """
        npz_files = sorted([f for f in self.data_dir.glob("*.npz")])
        
        print(f"Found {len(npz_files):,} NPZ files")
        print(f"Extracting samples with trajectory_length={self.trajectory_length}...")
        
        # Group files by MMSI and type
        mmsi_data = {}  # mmsi -> {'type': type_code, 'file': file_path}
        
        for npz_file in npz_files:
            try:
                data = np.load(npz_file, allow_pickle=True)
                
                if 'record_length' not in data or 'type' not in data:
                    continue
                
                record_length = int(data['record_length'])
                ship_type = int(data['type'])
                
                # Skip if record_length < trajectory_length
                if record_length < self.trajectory_length:
                    continue
                
                mmsi = npz_file.stem
                mmsi_data[mmsi] = {
                    'type': ship_type,
                    'file': npz_file,
                    'record_length': record_length
                }
            except Exception as e:
                continue
        
        print(f"Valid files (record_length >= {self.trajectory_length}): {len(mmsi_data):,}")
        
        # Split by MMSI (to avoid data leakage)
        train_mmsis, test_mmsis = self._split_by_mmsi(mmsi_data)
        
        # Select MMSIs based on mode
        if self.mode == 'train':
            selected_mmsis = train_mmsis
        else:
            selected_mmsis = test_mmsis
        
        print(f"{self.mode.capitalize()} set: {len(selected_mmsis):,} MMSIs")
        
        # Extract samples using sliding window
        total_samples = 0
        for mmsi in selected_mmsis:
            samples = self._extract_samples(mmsi_data[mmsi])
            self.samples.extend(samples)
            total_samples += len(samples)
        
        print(f"Total samples in {self.mode} set: {len(self.samples):,}")
        print(f"Average samples per MMSI: {total_samples/len(selected_mmsis):.2f}\n")
    
    def _split_by_mmsi(self, mmsi_data):
        """
        Split MMSIs into train and test sets (80/20)
        Ensure each type's distribution is approximately 8:2
        """
        # Group MMSIs by type
        type_mmsis = defaultdict(list)
        for mmsi, info in mmsi_data.items():
            ship_type = info['type']
            type_mmsis[ship_type].append(mmsi)
        
        # Split each type separately
        train_mmsis = []
        test_mmsis = []
        
        random.seed(self.random_seed)
        
        for ship_type, mmsis in type_mmsis.items():
            random.shuffle(mmsis)
            split_idx = int(len(mmsis) * 0.8)
            train_mmsis.extend(mmsis[:split_idx])
            test_mmsis.extend(mmsis[split_idx:])
            print(f"Type {ship_type}xx: Train={len(mmsis[:split_idx]):,}, Test={len(mmsis[split_idx:]):,}")
        
        return train_mmsis, test_mmsis
    
    def _extract_samples(self, mmsi_info):
        """
        Extract samples from a single NPZ file using sliding window
        
        Parameters:
            mmsi_info: Dictionary with 'file', 'type', 'record_length'
        
        Returns:
            List of samples, each sample is (mmsi, features, label)
        """
        npz_file = mmsi_info['file']
        ship_type = mmsi_info['type']
        record_length = mmsi_info['record_length']
        
        try:
            data = np.load(npz_file, allow_pickle=True)
            
            # Extract features
            longitude = data['longitude']
            latitude = data['latitude']
            sog = data['sog']
            cog_sin = data['cog_sin']
            cog_cos = data['cog_cos']
            time_norm = data['Time_interval_soft_handover_norm']
            
            # Stack features: shape (record_length, 6)
            # Features: longitude, latitude, sog, cog_sin, cog_cos, Time_interval_soft_handover_norm
            features = np.stack([
                longitude,
                latitude,
                sog,
                cog_sin,
                cog_cos,
                time_norm
            ], axis=1)
            
            # Create one-hot encoding for label
            type_idx = self.type_to_idx[ship_type]
            label = np.zeros(self.num_classes, dtype=np.float32)
            label[type_idx] = 1.0
            
            # Extract samples using sliding window (50% overlap)
            samples = []
            step_size = self.trajectory_length // 2  # 50% overlap
            
            start_idx = 0
            while start_idx + self.trajectory_length <= record_length:
                end_idx = start_idx + self.trajectory_length
                sample_features = features[start_idx:end_idx]  # Shape: (trajectory_length, 6)
                
                samples.append({
                    'mmsi': npz_file.stem,
                    'features': sample_features.astype(np.float32),
                    'label': label,
                    'type': ship_type
                })
                
                start_idx += step_size
            
            return samples
        
        except Exception as e:
            print(f"Error extracting samples from {npz_file.name}: {e}")
            return []
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """
        Get a sample
        
        Returns:
            features: numpy array of shape (trajectory_length, 6)
            label: numpy array of shape (7,) - one-hot encoded
            type: integer type code
        """
        sample = self.samples[idx]
        return {
            'features': sample['features'],
            'label': sample['label'],
            'type': sample['type'],
            'mmsi': sample['mmsi']
        }

