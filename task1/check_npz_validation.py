import numpy as np
from pathlib import Path
import sys

def check_npz_file(npz_file):
    """
    Check if NPZ file data is within valid ranges
    
    Parameters:
        npz_file: Path to NPZ file
    
    Returns:
        (is_valid, errors): Tuple of (boolean, list of error messages)
    """
    errors = []
    
    try:
        data = np.load(npz_file, allow_pickle=True)
        
        # Check longitude
        if 'longitude' in data:
            lon = data['longitude']
            lon_min = np.min(lon)
            lon_max = np.max(lon)
            if lon_min < -1.0 or lon_max > 1.0:
                errors.append(f"longitude out of range [-1,1]: [{lon_min:.6f}, {lon_max:.6f}]")
        
        # Check latitude
        if 'latitude' in data:
            lat = data['latitude']
            lat_min = np.min(lat)
            lat_max = np.max(lat)
            if lat_min < -1.0 or lat_max > 1.0:
                errors.append(f"latitude out of range [-1,1]: [{lat_min:.6f}, {lat_max:.6f}]")
        
        # Check SOG
        if 'sog' in data:
            sog = data['sog']
            sog_min = np.min(sog)
            sog_max = np.max(sog)
            if sog_min < 0.0 or sog_max > 1.0:
                errors.append(f"sog out of range [0,1]: [{sog_min:.6f}, {sog_max:.6f}]")
        
        # Check COG sin
        if 'cog_sin' in data:
            cog_sin = data['cog_sin']
            cog_sin_min = np.min(cog_sin)
            cog_sin_max = np.max(cog_sin)
            if cog_sin_min < -1.0 or cog_sin_max > 1.0:
                errors.append(f"cog_sin out of range [-1,1]: [{cog_sin_min:.6f}, {cog_sin_max:.6f}]")
        
        # Check COG cos
        if 'cog_cos' in data:
            cog_cos = data['cog_cos']
            cog_cos_min = np.min(cog_cos)
            cog_cos_max = np.max(cog_cos)
            if cog_cos_min < -1.0 or cog_cos_max > 1.0:
                errors.append(f"cog_cos out of range [-1,1]: [{cog_cos_min:.6f}, {cog_cos_max:.6f}]")
        
        # Check Time_interval_soft_handover_norm
        norm_field_name = 'Time_interval_soft_handover_norm'
        if norm_field_name in data:
            time_norm = data[norm_field_name]
            time_norm_min = np.min(time_norm)
            time_norm_max = np.max(time_norm)
            if time_norm_min < 0.0 or time_norm_max > 1.0:
                errors.append(f"{norm_field_name} out of range [0,1]: [{time_norm_min:.6f}, {time_norm_max:.6f}]")
        
        return len(errors) == 0, errors
    
    except Exception as e:
        return False, [f"Error reading file: {e}"]


def check_all_npz_files(npz_dir):
    """
    Check all NPZ files in a directory
    
    Parameters:
        npz_dir: Directory containing NPZ files
    """
    npz_path = Path(npz_dir)
    
    if not npz_path.exists():
        print(f"Error: Directory not found: {npz_dir}")
        return
    
    if not npz_path.is_dir():
        print(f"Error: Path is not a directory: {npz_dir}")
        return
    
    # Find all NPZ files
    npz_files = sorted([f for f in npz_path.glob("*.npz")])
    
    if not npz_files:
        print(f"Error: No NPZ files found in {npz_dir}")
        return
    
    print("=" * 60)
    print("NPZ File Validation Check")
    print("=" * 60)
    print(f"\nDirectory: {npz_dir}")
    print(f"Found {len(npz_files):,} NPZ files\n")
    print("Validation Criteria:")
    print("  - longitude: [-1, 1]")
    print("  - latitude: [-1, 1]")
    print("  - sog: [0, 1]")
    print("  - cog_sin: [-1, 1]")
    print("  - cog_cos: [-1, 1]")
    print("  - Time_interval_soft_handover_norm: [0, 1]")
    print("\nChecking files...")
    print("-" * 60)
    
    valid_count = 0
    invalid_count = 0
    error_count = 0
    invalid_files = []
    
    for idx, npz_file in enumerate(npz_files, 1):
        is_valid, errors = check_npz_file(npz_file)
        
        if errors:
            if len(errors) == 1 and "Error reading file" in errors[0]:
                error_count += 1
                if error_count <= 10:
                    print(f"  [{idx}/{len(npz_files)}] ERROR: {npz_file.name}")
                    print(f"    {errors[0]}")
            else:
                invalid_count += 1
                invalid_files.append((npz_file.name, errors))
                if invalid_count <= 10:
                    print(f"  [{idx}/{len(npz_files)}] INVALID: {npz_file.name}")
                    for error in errors:
                        print(f"    - {error}")
        else:
            valid_count += 1
        
        # Progress update every 1000 files
        if idx % 1000 == 0:
            print(f"Progress: {idx:,}/{len(npz_files):,} files checked "
                  f"(Valid: {valid_count:,}, Invalid: {invalid_count:,}, Errors: {error_count:,})")
    
    print("-" * 60)
    print("\n" + "=" * 60)
    print("Validation Results")
    print("=" * 60)
    print(f"\nTotal files: {len(npz_files):,}")
    print(f"  ✓ Valid: {valid_count:,} ({valid_count/len(npz_files)*100:.2f}%)")
    print(f"  ✗ Invalid: {invalid_count:,} ({invalid_count/len(npz_files)*100:.2f}%)")
    print(f"  ✗ Errors: {error_count:,} ({error_count/len(npz_files)*100:.2f}%)")
    
    if invalid_files:
        print(f"\nInvalid Files (showing first 20):")
        print("-" * 60)
        for filename, errors in invalid_files[:20]:
            print(f"\n{filename}:")
            for error in errors:
                print(f"  - {error}")
        
        if len(invalid_files) > 20:
            print(f"\n... and {len(invalid_files) - 20} more invalid files")
    
    if error_count > 10:
        print(f"\n... and {error_count - 10} more files with read errors")
    
    # Summary
    if invalid_count == 0 and error_count == 0:
        print("\n" + "=" * 60)
        print("✓ All files passed validation!")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("✗ Some files failed validation")
        print("=" * 60)
    
    print()


def main():
    if len(sys.argv) > 1:
        # From command line argument
        npz_dir = sys.argv[1].strip().strip('"').strip("'")
    else:
        # Interactive input
        npz_dir = input("\nEnter NPZ directory path: ").strip().strip('"').strip("'")
    
    if not npz_dir:
        print("Error: Directory path not provided")
        return
    
    check_all_npz_files(npz_dir)


if __name__ == "__main__":
    main()










