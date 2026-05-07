import csv
import os
import numpy as np
from pathlib import Path
import math

def load_ship_types(csv_file):
    """
    Load ship types from merged CSV file
    
    Parameters:
        csv_file: Path to merged ship types CSV
    
    Returns:
        ship_types_dict: Dictionary mapping MMSI -> {'sub_type': code, 'type': category}
    """
    ship_types_dict = {}
    
    if not csv_file.exists():
        print(f"Error: Ship types file not found: {csv_file}")
        return ship_types_dict
    
    try:
        with open(csv_file, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            for row in reader:
                mmsi = str(row.get('SHIP_MMSI', '')).strip()
                code = str(row.get('SHIP_TYPE_CODE', '')).strip()
                
                if mmsi and code:
                    # Normalize code (ensure 3 digits)
                    code = code.lstrip('0')
                    if not code:
                        code = '0'
                    if len(code) < 3:
                        code = code.zfill(3)
                    elif len(code) > 3:
                        code = code[:3]
                    
                    sub_type = int(code)
                    type_category = int(code[0]) if code[0].isdigit() else 0
                    
                    ship_types_dict[mmsi] = {
                        'sub_type': sub_type,
                        'type': type_category
                    }
    except Exception as e:
        print(f"Error reading ship types file: {e}")
        import traceback
        traceback.print_exc()
    
    return ship_types_dict


def normalize_coordinates(lon, lat, ref_lon=115.0, ref_lat=30.0):
    """
    Convert longitude/latitude to normalized plane coordinates
    
    Parameters:
        lon: Longitude
        lat: Latitude
        ref_lon: Reference longitude (default 115.0)
        ref_lat: Reference latitude (default 30.0)
    
    Returns:
        normalized_lon, normalized_lat: Normalized coordinates in [-1, 1]
    """
    # Convert to plane coordinates (km)
    km_north = (lat - ref_lat) * 111.0
    km_east = (lon - ref_lon) * (111.0 * math.cos(math.radians(ref_lat)))
    
    # Normalization range based on lon [100, 130] and lat [15, 45]
    # Calculate the corresponding km ranges
    lon_min, lon_max = 100.0, 130.0
    lat_min, lat_max = 15.0, 45.0
    
    km_east_min = (lon_min - ref_lon) * (111.0 * math.cos(math.radians(ref_lat)))
    km_east_max = (lon_max - ref_lon) * (111.0 * math.cos(math.radians(ref_lat)))
    km_north_min = (lat_min - ref_lat) * 111.0
    km_north_max = (lat_max - ref_lat) * 111.0
    
    # Normalize to [-1, 1]
    normalized_lon = 2.0 * (km_east - km_east_min) / (km_east_max - km_east_min) - 1.0
    normalized_lat = 2.0 * (km_north - km_north_min) / (km_north_max - km_north_min) - 1.0
    
    return normalized_lon, normalized_lat


def normalize_sog(sog_value):
    """
    Normalize SOG from [0, 300] to [0, 1]
    
    Parameters:
        sog_value: SOG value (in 0.1 knots)
    
    Returns:
        normalized_sog: Normalized value in [0, 1]
    """
    return sog_value / 300.0


def process_cog(cog_value):
    """
    Process COG (Course Over Ground) to sin and cos components
    
    Parameters:
        cog_value: COG value (in 0.1 degrees, range [0, 3600])
    
    Returns:
        cog_sin, cog_cos: Sin and cos components in [-1, 1]
    """
    # Convert from 0.1 degrees to degrees
    degrees = cog_value / 10.0
    # Convert to radians
    radians = math.radians(degrees)
    # Calculate sin and cos
    cog_sin = math.sin(radians)
    cog_cos = math.cos(radians)
    return cog_sin, cog_cos


def process_csv_to_npy(csv_file, ship_types_dict, output_dir):
    """
    Process a single CSV file and convert to NPY format
    
    Parameters:
        csv_file: Path to input CSV file
        ship_types_dict: Dictionary mapping MMSI -> ship type info
        output_dir: Output directory for NPY files
    
    Returns:
        success: Boolean indicating success
    """
    # Extract MMSI from filename
    mmsi = csv_file.stem.strip()
    
    # Check if CSV file exists
    if not csv_file.exists():
        print(f"  Warning: CSV file not found: {csv_file.name}, skipping")
        return False
    
    # Get ship type information
    if mmsi not in ship_types_dict:
        print(f"  Warning: MMSI {mmsi} not found in ship types, skipping")
        return False
    
    ship_info = ship_types_dict[mmsi]
    sub_type = ship_info['sub_type']
    type_category = ship_info['type']
    
    # Read CSV file and process data
    valid_data = []
    timestamps = []
    
    try:
        with open(csv_file, 'r', encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f)
            
            # Check required columns
            required_cols = ['longitude', 'latitude', 'sog', 'cog']
            missing_cols = [col for col in required_cols if col not in reader.fieldnames]
            
            # Try to find timestamp column (could be currTime, timestamp, etc.)
            timestamp_col = None
            for col_name in ['currTime', 'timestamp', 'time', 'curr_time']:
                if col_name in reader.fieldnames:
                    timestamp_col = col_name
                    break
            
            if missing_cols:
                print(f"  Warning: Missing columns {missing_cols}, skipping {csv_file.name}")
                return False
            
            if timestamp_col is None:
                print(f"  Warning: No timestamp column found, skipping {csv_file.name}")
                return False
            
            # Process each row
            for row in reader:
                try:
                    # Read longitude and latitude
                    lon_str = str(row.get('longitude', '')).strip()
                    lat_str = str(row.get('latitude', '')).strip()
                    
                    if not lon_str or not lat_str:
                        continue
                    
                    lon = float(lon_str)
                    lat = float(lat_str)
                    
                    # Check longitude and latitude range
                    if not (100 <= lon <= 130 and 15 <= lat <= 45):
                        continue
                    
                    # Read SOG
                    sog_str = str(row.get('sog', '')).strip()
                    if not sog_str:
                        continue
                    sog = float(sog_str)
                    if not (0 <= sog <= 300):
                        continue
                    
                    # Read COG
                    cog_str = str(row.get('cog', '')).strip()
                    if not cog_str:
                        continue
                    cog = float(cog_str)
                    if not (0 <= cog <= 3600):
                        continue
                    
                    # Read timestamp
                    ts_str = str(row.get(timestamp_col, '')).strip()
                    if not ts_str:
                        continue
                    
                    # Handle timestamp (could be 10-digit or 13-digit)
                    # Note: 10-digit timestamp is in seconds, 13-digit is in milliseconds
                    ts_float = float(ts_str)
                    if ts_float > 1e12:  # 13-digit timestamp (milliseconds)
                        ts = ts_float / 1000.0  # Convert to seconds (keep decimal precision)
                    elif ts_float < 1e9:  # Too small, might be wrong
                        continue
                    else:
                        # 10-digit timestamp (seconds), but user mentioned it might need conversion
                        # Check if it's actually milliseconds by value range
                        # Timestamps around 2019 should be around 1546xxx (10-digit) or 1546xxxxxxx (13-digit)
                        if ts_float > 1e10:  # Actually 11+ digits, treat as milliseconds
                            ts = ts_float / 1000.0
                        else:
                            ts = ts_float  # 10-digit timestamp already in seconds
                    
                    # Store valid data
                    valid_data.append({
                        'lon': lon,
                        'lat': lat,
                        'sog': sog,
                        'cog': cog,
                        'timestamp': ts
                    })
                    timestamps.append(ts)
                
                except (ValueError, TypeError) as e:
                    continue
        
        # Check if we have enough valid data
        if len(valid_data) < 64:
            print(f"  Skipping {csv_file.name}: Only {len(valid_data)} valid points (minimum 64)")
            return False
        
        # Sort by timestamp to ensure chronological order
        if len(timestamps) > 1:
            # Create list of (index, timestamp) pairs for sorting
            indexed_timestamps = [(i, timestamps[i]) for i in range(len(timestamps))]
            indexed_timestamps.sort(key=lambda x: x[1])  # Sort by timestamp
            
            # Reorder both valid_data and timestamps using sorted indices
            sorted_indices = [x[0] for x in indexed_timestamps]
            valid_data = [valid_data[i] for i in sorted_indices]
            timestamps = [timestamps[i] for i in sorted_indices]
        
        # Process data: normalize coordinates, SOG, COG
        processed_data = {
            'mmsi': int(mmsi),
            'sub_type': sub_type,
            'type': type_category,
            'longitude': [],
            'latitude': [],
            'sog': [],
            'cog_sin': [],
            'cog_cos': [],
            'time_interval': []
        }
        
        for i, data in enumerate(valid_data):
            # Normalize coordinates
            norm_lon, norm_lat = normalize_coordinates(data['lon'], data['lat'])
            processed_data['longitude'].append(norm_lon)
            processed_data['latitude'].append(norm_lat)
            
            # Normalize SOG
            norm_sog = normalize_sog(data['sog'])
            processed_data['sog'].append(norm_sog)
            
            # Process COG
            cog_sin, cog_cos = process_cog(data['cog'])
            processed_data['cog_sin'].append(cog_sin)
            processed_data['cog_cos'].append(cog_cos)
            
            # Calculate time interval (in seconds, keep decimal precision)
            if i == 0:
                time_interval = 0.0
            else:
                time_interval = float(timestamps[i]) - float(timestamps[i-1])
                # Ensure non-negative
                if time_interval < 0:
                    time_interval = 0.0
            
            processed_data['time_interval'].append(time_interval)
        
        # Add record_length
        record_length = len(processed_data['longitude'])
        
        # Convert to numpy arrays
        npy_data = {
            'mmsi': np.int64(processed_data['mmsi']),
            'sub_type': np.int32(processed_data['sub_type']),
            'type': np.int32(processed_data['type']),
            'longitude': np.array(processed_data['longitude'], dtype=np.float32),
            'latitude': np.array(processed_data['latitude'], dtype=np.float32),
            'sog': np.array(processed_data['sog'], dtype=np.float32),
            'cog_sin': np.array(processed_data['cog_sin'], dtype=np.float32),
            'cog_cos': np.array(processed_data['cog_cos'], dtype=np.float32),
            'time_interval': np.array(processed_data['time_interval'], dtype=np.float32),
            'record_length': np.int32(record_length)
        }
        
        # Save NPZ file (using savez to save dictionary)
        # Note: np.savez_compressed automatically adds .npz extension
        output_file = output_dir / f"{mmsi}"
        np.savez_compressed(output_file, **npy_data)
        
        # Clean up any incorrectly named files (e.g., .npy.npz or .npz.npz)
        old_files = [
            output_dir / f"{mmsi}.npy.npz",
            output_dir / f"{mmsi}.npz.npz",
            output_dir / f"{mmsi}.npy"
        ]
        for old_file in old_files:
            if old_file.exists():
                try:
                    old_file.unlink()
                except:
                    pass
        
        return True
    
    except Exception as e:
        print(f"  Error processing {csv_file.name}: {e}")
        import traceback
        traceback.print_exc()
        return False


def process_all_csv_files(input_dir, ship_types_file, output_dir):
    """
    Process all CSV files in input directory and convert to NPY format
    
    Parameters:
        input_dir: Input directory containing CSV files
        ship_types_file: Path to merged ship types CSV file
        output_dir: Output directory for NPY files
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    ship_types_path = Path(ship_types_file)
    
    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load ship types
    print("Loading ship types...")
    ship_types_dict = load_ship_types(ship_types_path)
    print(f"  Loaded {len(ship_types_dict):,} ship types\n")
    
    # Find all CSV files
    csv_files = sorted([f for f in input_path.glob("*.csv")])
    
    if not csv_files:
        print(f"Error: No CSV files found in {input_dir}")
        return
    
    print(f"Found {len(csv_files):,} CSV files\n")
    print("Processing files...")
    print("-" * 60)
    
    success_count = 0
    skip_count = 0
    error_count = 0
    
    for idx, csv_file in enumerate(csv_files, 1):
        if process_csv_to_npy(csv_file, ship_types_dict, output_path):
            success_count += 1
        else:
            skip_count += 1
        
        # Progress update every 100 files
        if idx % 100 == 0:
            print(f"Progress: {idx:,}/{len(csv_files):,} files processed "
                  f"(Success: {success_count:,}, Skipped: {skip_count:,}, Errors: {error_count:,})")
    
    print("-" * 60)
    print("\nProcessing completed!")
    print("=" * 60)
    print(f"Total files: {len(csv_files):,}")
    print(f"  - Successfully processed: {success_count:,}")
    print(f"  - Skipped: {skip_count:,}")
    print(f"  - Errors: {error_count:,}")
    print(f"\nOutput directory: {output_path}")
    print("=" * 60 + "\n")


def main():
    input_dir = r"F:\Datasets\AIS_data\data_MMSI_match\tb_summary"
    ship_types_file = r"F:\Datasets\AIS_data\data_MMSI_match\汇总船舶类型.csv"
    output_dir = r"F:\Datasets\AIS_data\data_MMSI_match\tb_npz"
    
    print("=" * 60)
    print("AIS Data Preprocessing Tool (CSV to NPZ)")
    print("=" * 60)
    print(f"\nInput directory: {input_dir}")
    print(f"Ship types file: {ship_types_file}")
    print(f"Output directory: {output_dir}\n")
    
    process_all_csv_files(input_dir, ship_types_file, output_dir)


if __name__ == "__main__":
    main()

