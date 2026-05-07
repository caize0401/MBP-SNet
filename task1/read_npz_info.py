import numpy as np
import sys
from pathlib import Path

def read_npz_info(npz_file):
    """
    Read NPZ file and print complete information
    
    Parameters:
        npz_file: Path to NPZ file
    """
    npz_path = Path(npz_file)
    
    if not npz_path.exists():
        print(f"Error: File not found: {npz_file}")
        return
    
    print("=" * 60)
    print(f"NPZ File Information: {npz_path.name}")
    print("=" * 60)
    
    try:
        # Load NPZ file
        data = np.load(npz_file, allow_pickle=True)
        
        # Get all keys
        keys = list(data.keys())
        print(f"\nTotal fields: {len(keys)}")
        print(f"Fields: {', '.join(keys)}\n")
        
        # Print information for each field
        for key in keys:
            value = data[key]
            print("-" * 60)
            print(f"Field: {key}")
            print(f"  Type: {type(value)}")
            print(f"  Dtype: {value.dtype}")
            print(f"  Shape: {value.shape}")
            
            # Check if scalar or array
            if value.ndim == 0:
                # Scalar value
                print(f"  Value: {value}")
            else:
                # Array
                print(f"  Size: {value.size}")
                print(f"  Min: {np.min(value)}")
                print(f"  Max: {np.max(value)}")
                print(f"  Mean: {np.mean(value):.6f}")
                print(f"  Std: {np.std(value):.6f}")
                
                # Print first few values for arrays
                if value.size <= 20:
                    print(f"  All values: {value}")
                else:
                    print(f"  First 10 values: {value[:10]}")
                    print(f"  Last 10 values: {value[-10:]}")
        
        print("\n" + "=" * 60)
        print("Summary Statistics")
        print("=" * 60)
        
        # Print summary
        if 'record_length' in keys:
            record_length = int(data['record_length'])
            print(f"\nRecord Length: {record_length:,}")
        
        if 'mmsi' in keys:
            print(f"MMSI: {int(data['mmsi'])}")
        
        if 'sub_type' in keys:
            print(f"Sub Type: {int(data['sub_type'])}")
        
        if 'type' in keys:
            print(f"Type (Category): {int(data['type'])}")
        
        # Array statistics
        array_fields = ['longitude', 'latitude', 'sog', 'cog_sin', 'cog_cos', 'time_interval', 'Time_interval_soft_handover_norm']
        print("\nArray Statistics:")
        for field in array_fields:
            if field in keys:
                arr = data[field]
                print(f"  {field}:")
                print(f"    Length: {len(arr):,}")
                print(f"    Range: [{np.min(arr):.6f}, {np.max(arr):.6f}]")
                print(f"    Mean: {np.mean(arr):.6f}, Std: {np.std(arr):.6f}")
        
        print("\n" + "=" * 60)
        
    except Exception as e:
        print(f"Error reading NPZ file: {e}")
        import traceback
        traceback.print_exc()


def main():
    if len(sys.argv) > 1:
        # From command line argument
        npz_file = sys.argv[1].strip().strip('"').strip("'")
    else:
        # Interactive input
        npz_file = input("\nEnter NPZ file path: ").strip().strip('"').strip("'")
    
    if not npz_file:
        print("Error: NPZ file path not provided")
        return
    
    read_npz_info(npz_file)


if __name__ == "__main__":
    main()

