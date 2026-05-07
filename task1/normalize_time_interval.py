import numpy as np
from pathlib import Path
import math

def soft_handover_sigmoid(t, k=5, t_star=300):
    """
    Soft handover function (Sigmoid)
    
    Parameters:
        t: Time interval value
        k: Sigmoid steepness parameter (default: 5)
        t_star: Transition point (default: 300)
    
    Returns:
        s(t): Sigmoid value in [0, 1]
    """
    # Avoid overflow by clipping the exponent
    # When t >> t_star, exp(-k*(t-t_star)) -> 0, so s(t) -> 1
    # When t << t_star, exp(-k*(t-t_star)) -> inf, so s(t) -> 0
    exponent = -k * (t - t_star)
    # Clip exponent to avoid overflow (exp(700) is near float64 max)
    exponent_clipped = np.clip(exponent, -700, 700)
    return 1.0 / (1.0 + np.exp(exponent_clipped))


def nonlinear_function(t, t_seg=0.8, t_star=300, T=259200):
    """
    Nonlinear part of the normalization
    
    Parameters:
        t: Time interval value
        t_seg: Segmentation parameter (default: 0.8)
        t_star: Transition point (default: 300)
        T: Maximum time scale (default: 259200 seconds = 3 days)
    
    Returns:
        f_nonlinear(t): Nonlinear normalized value
    """
    # Handle case when t < t_star
    if isinstance(t, np.ndarray):
        result = np.zeros_like(t)
        mask = t >= t_star
        result[mask] = t_seg + (1 - t_seg) * (np.log10(1 + t[mask] - t_star) / np.log10(T))
        result[~mask] = t_seg + (1 - t_seg) * (np.log10(1 + np.maximum(0, t[~mask] - t_star)) / np.log10(T))
        return result
    else:
        if t >= t_star:
            return t_seg + (1 - t_seg) * (math.log10(1 + t - t_star) / math.log10(T))
        else:
            return t_seg + (1 - t_seg) * (math.log10(1 + max(0, t - t_star)) / math.log10(T))


def linear_function(t, t_star=300):
    """
    Linear part of the normalization
    
    Parameters:
        t: Time interval value
        t_star: Transition point (default: 300)
    
    Returns:
        f_linear(t): Linear normalized value
    """
    return (0.8 / 300.0) * t


def normalize_time_interval(time_interval, k=5, t_star=300, t_seg=0.8, T=259200):
    """
    Normalize time interval using soft handover method
    
    Parameters:
        time_interval: Time interval value(s) in seconds
        k: Sigmoid steepness parameter (default: 5)
        t_star: Transition point (default: 300)
        t_seg: Segmentation parameter (default: 0.8)
        T: Maximum time scale (default: 259200 seconds = 3 days)
    
    Returns:
        Normalized time interval value(s)
    """
    # Convert to numpy array if scalar
    is_scalar = not isinstance(time_interval, np.ndarray)
    if is_scalar:
        t = np.array([time_interval])
    else:
        t = time_interval.copy()
    
    # Calculate components
    s_t = soft_handover_sigmoid(t, k=k, t_star=t_star)
    f_nonlinear_t = nonlinear_function(t, t_seg=t_seg, t_star=t_star, T=T)
    f_linear_t = linear_function(t, t_star=t_star)
    
    # Final fusion formula: t_norm = s(t)·f_nonlinear(t) + (1-s(t))·f_linear(t)
    t_norm = s_t * f_nonlinear_t + (1 - s_t) * f_linear_t
    
    if is_scalar:
        return t_norm[0]
    else:
        return t_norm


def process_npz_file(npz_file, output_dir):
    """
    Process a single NPZ file and add normalized time interval
    
    Parameters:
        npz_file: Path to input NPZ file
        output_dir: Output directory for processed NPZ files
    
    Returns:
        success: Boolean indicating success
    """
    try:
        # Load NPZ file
        data = np.load(npz_file, allow_pickle=True)
        
        if 'time_interval' not in data:
            print(f"  Warning: {npz_file.name} has no time_interval field")
            return False
        
        time_interval = data['time_interval']
        
        # Normalize time interval
        time_interval_norm = normalize_time_interval(time_interval)
        
        # Create new data dictionary
        new_data = {}
        for key in data.keys():
            new_data[key] = data[key]
        
        # Add normalized time interval
        new_data['Time_interval_soft_handover_norm'] = time_interval_norm.astype(np.float32)
        
        # Save to new NPZ file
        output_file = output_dir / npz_file.name
        np.savez_compressed(output_file, **new_data)
        
        return True
    
    except Exception as e:
        print(f"  Error processing {npz_file.name}: {e}")
        import traceback
        traceback.print_exc()
        return False


def process_all_npz_files(input_dir, output_dir):
    """
    Process all NPZ files and add normalized time interval
    
    Parameters:
        input_dir: Input directory containing NPZ files
        output_dir: Output directory for processed NPZ files
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    if not input_path.exists():
        print(f"Error: Input directory not found: {input_dir}")
        return
    
    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all NPZ files
    npz_files = sorted([f for f in input_path.glob("*.npz")])
    
    if not npz_files:
        print(f"Error: No NPZ files found in {input_dir}")
        return
    
    print("=" * 60)
    print("Time Interval Normalization Tool")
    print("=" * 60)
    print(f"\nInput directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"\nFound {len(npz_files):,} NPZ files\n")
    print("Processing files...")
    print("-" * 60)
    
    success_count = 0
    error_count = 0
    
    for idx, npz_file in enumerate(npz_files, 1):
        if process_npz_file(npz_file, output_path):
            success_count += 1
        else:
            error_count += 1
        
        # Progress update every 1000 files
        if idx % 1000 == 0:
            print(f"Progress: {idx:,}/{len(npz_files):,} files processed "
                  f"(Success: {success_count:,}, Errors: {error_count:,})")
    
    print("-" * 60)
    print("\nProcessing completed!")
    print("=" * 60)
    print(f"Total files: {len(npz_files):,}")
    print(f"  - Successfully processed: {success_count:,}")
    print(f"  - Errors: {error_count:,}")
    print(f"\nOutput directory: {output_path}")
    print("=" * 60 + "\n")


def main():
    input_dir = r"F:\Datasets\AIS_data\data_MMSI_match\tb_npz"
    output_dir = r"F:\Datasets\AIS_data\data_MMSI_match\tb_npz_normalized"
    
    print("=" * 60)
    print("Time Interval Normalization Tool")
    print("Soft Handover Normalization Method")
    print("=" * 60)
    print(f"\nParameters:")
    print(f"  k (Sigmoid steepness): 5")
    print(f"  t* (Transition point): 300 seconds")
    print(f"  t_seg (Segmentation): 0.8")
    print(f"  T (Max time scale): 259200 seconds (3 days)\n")
    
    process_all_npz_files(input_dir, output_dir)


if __name__ == "__main__":
    main()

