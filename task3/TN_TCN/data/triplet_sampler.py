import torch
from torch.utils.data import Sampler
import random
from collections import defaultdict
import numpy as np


class TripletBatchSampler(Sampler):
    """
    Custom sampler for Triplet Network training
    Each batch: randomly select C=7 classes, each class selects P samples
    batch_size = C × P
    """
    def __init__(self, dataset, batch_size, num_classes=7, random_seed=42):
        """
        Parameters:
            dataset: AISDataset instance
            batch_size: Total batch size (will be divided into C classes)
            num_classes: Number of classes (default: 7)
            random_seed: Random seed
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_classes = num_classes
        self.random_seed = random_seed
        
        # Calculate P (samples per class)
        self.P = batch_size // num_classes
        self.remainder = batch_size % num_classes
        
        # Group samples by class
        self.class_samples = defaultdict(list)
        for idx in range(len(dataset)):
            sample = dataset.samples[idx]
            type_idx = sample['type_idx']
            self.class_samples[type_idx].append(idx)
        
        # Print samples per class for debugging
        print(f"\nTripletBatchSampler: Samples per class:")
        for class_idx in range(self.num_classes):
            if class_idx in self.class_samples:
                num_samples = len(self.class_samples[class_idx])
                print(f"  Class {class_idx}: {num_samples:,} samples")
            else:
                print(f"  Class {class_idx}: 0 samples")
        
        # Ensure all classes have at least P samples
        min_samples = min(len(samples) for samples in self.class_samples.values()) if self.class_samples else 0
        if min_samples < self.P:
            print(f"\nWarning: Some classes have fewer than {self.P} samples. "
                  f"Minimum: {min_samples}, P={self.P}")
        
        # Create batches
        self.batches = self._create_batches()
        print(f"Total batches created: {len(self.batches)}\n")
    
    def _create_batches(self):
        """Create batches following the sampling strategy
        Allow samples to be reused within the same epoch to increase batch count
        """
        random.seed(self.random_seed)
        np.random.seed(self.random_seed)
        
        batches = []
        all_class_indices = list(range(self.num_classes))
        
        # Store original samples for each class (for reuse)
        original_class_samples = {}
        for class_idx in self.class_samples:
            original_class_samples[class_idx] = self.class_samples[class_idx].copy()
        
        # Shuffle samples within each class
        for class_idx in self.class_samples:
            random.shuffle(self.class_samples[class_idx])
        
        # Calculate how many batches each class can contribute
        samples_per_class_list = []
        for class_idx in range(self.num_classes):
            if class_idx in self.class_samples:
                samples_per_class_list.append(len(self.class_samples[class_idx]))
            else:
                samples_per_class_list.append(0)
        
        min_samples = min(samples_per_class_list) if samples_per_class_list else 0
        if min_samples < self.P:
            # Not enough samples to form even one batch
            return batches
        
        # Calculate target number of batches based on total samples
        # Use the average samples per class to estimate batch count
        total_samples = sum(samples_per_class_list)
        avg_samples_per_class = total_samples / self.num_classes if self.num_classes > 0 else 0
        
        # Target: use all samples at least once, allow reuse for more batches
        # Estimate batches: total_samples / batch_size, but ensure we can form batches
        target_batches = max(
            int(total_samples / self.batch_size),  # At least use all samples once
            min_samples // self.P  # At least use the limiting class's samples
        )
        
        # Use circular sampling: track current position for each class
        class_positions = {class_idx: 0 for class_idx in range(self.num_classes)}
        
        # Create batches with sample reuse
        for batch_idx in range(target_batches):
            batch_indices = []
            
            # Randomly select C classes (all 7 classes)
            selected_classes = all_class_indices.copy()
            random.shuffle(selected_classes)
            
            # Calculate samples per class (distribute remainder randomly)
            samples_per_class = [self.P] * self.num_classes
            for i in range(self.remainder):
                samples_per_class[i] += 1
            
            # Select samples from each class using circular sampling
            can_form_batch = True
            for class_idx, num_samples in zip(selected_classes, samples_per_class):
                class_samples = self.class_samples[class_idx]
                if len(class_samples) == 0:
                    can_form_batch = False
                    break
                
                # Get samples using circular indexing
                selected = []
                pos = class_positions[class_idx]
                for _ in range(num_samples):
                    selected.append(class_samples[pos])
                    pos = (pos + 1) % len(class_samples)
                
                batch_indices.extend(selected)
                class_positions[class_idx] = pos  # Update position
            
            # If we can form a complete batch, add it
            if can_form_batch and len(batch_indices) == self.batch_size:
                batches.append(batch_indices)
            else:
                # If we can't form a complete batch, stop
                break
        
        return batches
    
    def __iter__(self):
        random.shuffle(self.batches)
        return iter(self.batches)
    
    def __len__(self):
        return len(self.batches)


def construct_triplets(batch, dataset, random_seed=42):
    """
    Construct triplets from a batch
    
    Triplet construction:
    - Anchor: any sample
    - Positive: equal probability of selecting:
        * Same MMSI different sample, OR
        * Different MMSI same class sample
    - Negative: equal probability of selecting other class sample
    
    Parameters:
        batch: Batch dictionary from DataLoader
        dataset: AISDataset instance
        random_seed: Random seed
    
    Returns:
        Dictionary with anchor, positive, negative indices and labels
    """
    random.seed(random_seed)
    np.random.seed(random_seed)
    
    batch_size = len(batch['features'])
    mmsis = batch['mmsi']
    type_indices = batch['type_idx']
    batch_indices = batch['idx']  # Dataset indices for samples in this batch
    
    anchor_indices = []
    positive_indices = []
    negative_indices = []
    anchor_labels = []
    positive_labels = []
    negative_labels = []
    
    # For each sample in batch, construct a triplet
    for i in range(batch_size):
        anchor_idx = batch_indices[i]  # Dataset index
        anchor_mmsi = mmsis[i]
        anchor_type = type_indices[i]
        
        # Select positive
        # Option 1: Same MMSI different sample (50% probability)
        # Option 2: Different MMSI same class (50% probability)
        if random.random() < 0.5:
            # Same MMSI different sample
            mmsi_samples = dataset.get_mmsi_samples(anchor_mmsi)
            # Remove current sample
            mmsi_samples = [idx for idx in mmsi_samples if idx != anchor_idx]
            if len(mmsi_samples) > 0:
                positive_idx = random.choice(mmsi_samples)
            else:
                # Fallback: different MMSI same class
                type_samples = dataset.get_type_samples(anchor_type)
                type_samples = [idx for idx in type_samples if idx != anchor_idx]
                positive_idx = random.choice(type_samples) if len(type_samples) > 0 else anchor_idx
        else:
            # Different MMSI same class
            type_samples = dataset.get_type_samples(anchor_type)
            type_samples = [idx for idx in type_samples if dataset.samples[idx]['mmsi'] != anchor_mmsi]
            if len(type_samples) > 0:
                positive_idx = random.choice(type_samples)
            else:
                # Fallback: same MMSI different sample
                mmsi_samples = dataset.get_mmsi_samples(anchor_mmsi)
                mmsi_samples = [idx for idx in mmsi_samples if idx != anchor_idx]
                positive_idx = random.choice(mmsi_samples) if len(mmsi_samples) > 0 else anchor_idx
        
        # Select negative: different class
        negative_type = random.choice([t for t in range(dataset.num_classes) if t != anchor_type])
        negative_samples = dataset.get_type_samples(negative_type)
        if len(negative_samples) > 0:
            negative_idx = random.choice(negative_samples)
        else:
            # Fallback: use any sample from different class
            all_samples = list(range(len(dataset)))
            negative_samples = [idx for idx in all_samples if dataset.samples[idx]['type_idx'] != anchor_type]
            negative_idx = random.choice(negative_samples) if len(negative_samples) > 0 else anchor_idx
        
        anchor_indices.append(anchor_idx)
        positive_indices.append(positive_idx)
        negative_indices.append(negative_idx)
        
        # Get labels
        anchor_labels.append(dataset.samples[anchor_idx]['label'])
        positive_labels.append(dataset.samples[positive_idx]['label'])
        negative_labels.append(dataset.samples[negative_idx]['label'])
    
    return {
        'anchor_indices': anchor_indices,
        'positive_indices': positive_indices,
        'negative_indices': negative_indices,
        'anchor_labels': np.array(anchor_labels),
        'positive_labels': np.array(positive_labels),
        'negative_labels': np.array(negative_labels)
    }





