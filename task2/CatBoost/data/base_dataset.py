import numpy as np
from pathlib import Path
from collections import defaultdict
import random
from scipy.spatial import ConvexHull
import math

class LightGBMDataset:
    """
    LightGBM Dataset for Ship Type Classification
    
    Extracts handcrafted features from trajectory samples:
    - Trajectory-derived features (11 features)
    - Position report features (5 features per report, multiple reports)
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
    
    def _calculate_distance(self, lon1, lat1, lon2, lat2):
        """
        Calculate distance between two points (normalized coordinates)
        Since coordinates are normalized to [-1, 1], we use Euclidean distance
        """
        return math.sqrt((lon2 - lon1)**2 + (lat2 - lat1)**2)
    
    def _calculate_trajectory_length(self, longitudes, latitudes):
        """
        Calculate total trajectory length
        """
        total_length = 0.0
        for i in range(1, len(longitudes)):
            total_length += self._calculate_distance(
                longitudes[i-1], latitudes[i-1],
                longitudes[i], latitudes[i]
            )
        return total_length
    
    def _calculate_net_distance(self, longitudes, latitudes):
        """
        Calculate net distance (straight-line distance from start to end)
        """
        if len(longitudes) < 2:
            return 0.0
        return self._calculate_distance(
            longitudes[0], latitudes[0],
            longitudes[-1], latitudes[-1]
        )
    
    def _calculate_convex_hull_area(self, longitudes, latitudes):
        """
        Calculate convex hull area
        """
        if len(longitudes) < 3:
            return 0.0
        
        try:
            points = np.column_stack((longitudes, latitudes))
            hull = ConvexHull(points)
            return hull.volume  # In 2D, volume is area
        except:
            return 0.0
    
    def _cog_from_sin_cos(self, cog_sin, cog_cos):
        """
        Convert COG from sin/cos back to angle (in degrees)
        """
        cog_rad = math.atan2(cog_sin, cog_cos)
        cog_deg = math.degrees(cog_rad)
        if cog_deg < 0:
            cog_deg += 360
        return cog_deg
    
    def _cog_difference(self, cog1_deg, cog2_deg):
        """
        Calculate COG difference considering circular nature
        """
        diff = cog2_deg - cog1_deg
        if diff > 180:
            diff -= 360
        elif diff < -180:
            diff += 360
        return diff
    
    def _extract_trajectory_features(self, sample_features):
        """
        Extract trajectory-derived features from a sample
        
        Parameters:
            sample_features: numpy array of shape (trajectory_length, 6)
                            [longitude, latitude, sog, cog_sin, cog_cos, time_norm]
        
        Returns:
            features: numpy array of 11 trajectory-derived features
        """
        longitudes = sample_features[:, 0]
        latitudes = sample_features[:, 1]
        sog = sample_features[:, 2]
        cog_sin = sample_features[:, 3]
        cog_cos = sample_features[:, 4]
        time_norm = sample_features[:, 5]
        
        # Calculate total duration (sum of normalized time intervals)
        total_duration = np.sum(time_norm)
        if total_duration == 0:
            total_duration = 1e-6  # Avoid division by zero
        
        # 1. Normalized trajectory length
        trajectory_length = self._calculate_trajectory_length(longitudes, latitudes)
        norm_trajectory_length = trajectory_length / total_duration
        
        # 2. Normalized net distance
        net_distance = self._calculate_net_distance(longitudes, latitudes)
        norm_net_distance = net_distance / total_duration
        
        # 3. Normalized convex hull area
        convex_hull_area = self._calculate_convex_hull_area(longitudes, latitudes)
        norm_convex_hull_area = convex_hull_area / total_duration
        
        # 4. SOG change sum (absolute differences)
        sog_changes = np.abs(np.diff(sog))
        sog_change_sum = np.sum(sog_changes) / total_duration
        
        # 5-7. COG statistics
        cog_deg = np.array([self._cog_from_sin_cos(s, c) for s, c in zip(cog_sin, cog_cos)])
        
        # COG change sum (signed differences)
        cog_changes = []
        for i in range(1, len(cog_deg)):
            cog_changes.append(self._cog_difference(cog_deg[i-1], cog_deg[i]))
        cog_change_sum = np.sum(cog_changes) / total_duration if len(cog_changes) > 0 else 0.0
        
        # COG absolute change sum
        cog_abs_changes = np.abs(cog_changes)
        cog_abs_change_sum = np.sum(cog_abs_changes) / total_duration if len(cog_abs_changes) > 0 else 0.0
        
        # Average COG (average sin/cos then convert to angle)
        avg_cog_sin = np.mean(cog_sin)
        avg_cog_cos = np.mean(cog_cos)
        avg_cog_deg = self._cog_from_sin_cos(avg_cog_sin, avg_cog_cos)
        
        # Average SOG
        avg_sog = np.mean(sog)
        
        # COG variance
        cog_variance = np.var(cog_deg)
        
        # SOG variance
        sog_variance = np.var(sog)
        
        features = np.array([
            norm_trajectory_length,
            norm_net_distance,
            norm_convex_hull_area,
            sog_change_sum,
            cog_change_sum,
            cog_abs_change_sum,
            avg_cog_deg,
            avg_sog,
            cog_variance,
            sog_variance
        ], dtype=np.float32)
        
        return features
    
    def _extract_position_reports(self, sample_features):
        """
        Extract position report features
        
        For each sample, find the closest position report to Beijing time 00:00:00
        If not available, use the middle point of the sample
        
        Parameters:
            sample_features: numpy array of shape (trajectory_length, 6)
        
        Returns:
            position_features: numpy array of 5 features [lon, lat, sog, cog_sin, cog_cos, time_norm]
        """
        # Since we don't have actual timestamps in NPZ files,
        # we use the middle point as the position report
        mid_idx = len(sample_features) // 2
        position_report = sample_features[mid_idx]
        
        # Extract features: longitude, latitude, sog, cog_sin, cog_cos, time_norm
        position_features = np.array([
            position_report[0],  # longitude
            position_report[1],  # latitude
            position_report[2],  # sog
            position_report[3],  # cog_sin
            position_report[4],  # cog_cos
            position_report[5]   # time_norm
        ], dtype=np.float32)
        
        return position_features
    
    def _extract_samples(self, mmsi_info):
        """
        Extract samples from a single NPZ file using sliding window
        
        Parameters:
            mmsi_info: Dictionary with 'file', 'type', 'record_length'
        
        Returns:
            List of samples, each sample contains features and label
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
            features = np.stack([
                longitude,
                latitude,
                sog,
                cog_sin,
                cog_cos,
                time_norm
            ], axis=1)
            
            # Create label
            type_idx = self.type_to_idx[ship_type]
            
            # Extract samples using sliding window (50% overlap)
            samples = []
            step_size = self.trajectory_length // 2  # 50% overlap
            
            start_idx = 0
            while start_idx + self.trajectory_length <= record_length:
                end_idx = start_idx + self.trajectory_length
                sample_features = features[start_idx:end_idx]  # Shape: (trajectory_length, 6)
                
                # Extract trajectory-derived features (11 features)
                trajectory_features = self._extract_trajectory_features(sample_features)
                
                # Extract position report features (6 features: lon, lat, sog, cog_sin, cog_cos, time_norm)
                position_features = self._extract_position_reports(sample_features)
                
                # Combine all features: 11 + 6 = 17 features
                combined_features = np.concatenate([trajectory_features, position_features])
                
                samples.append({
                    'mmsi': npz_file.stem,
                    'features': combined_features.astype(np.float32),
                    'label': type_idx,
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
            Dictionary with 'features', 'label', 'type', 'mmsi'
        """
        sample = self.samples[idx]
        return sample
    
    def get_all_data(self):
        """
        Get all features and labels as numpy arrays (for LightGBM)
        
        Returns:
            X: numpy array of shape (n_samples, n_features)
            y: numpy array of shape (n_samples,)
        """
        X = np.array([sample['features'] for sample in self.samples])
        y = np.array([sample['label'] for sample in self.samples])
        return X, y

