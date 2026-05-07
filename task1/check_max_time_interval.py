import numpy as np
from pathlib import Path
from collections import defaultdict

def check_max_time_interval(npz_dir):
    """
    Check the maximum time_interval value across all NPZ files
    
    Parameters:
        npz_dir: Directory containing NPZ files
    """
    npz_path = Path(npz_dir)
    
    if not npz_path.exists():
        print(f"Error: Directory not found: {npz_dir}")
        return
    
    # Find all NPZ files
    npz_files = sorted([f for f in npz_path.glob("*.npz")])
    
    if not npz_files:
        print(f"Error: No NPZ files found in {npz_dir}")
        return
    
    print("=" * 60)
    print("Checking Maximum Time Interval Across All NPZ Files")
    print("=" * 60)
    print(f"\nFound {len(npz_files):,} NPZ files\n")
    print("Processing files...")
    print("-" * 60)
    
    max_intervals = []
    files_with_max = []
    error_count = 0
    
    # Statistics for intervals > 24 hours
    threshold_24h = 24 * 3600  # 24 hours in seconds (86400)
    files_with_24h_plus = []  # Files that have at least one interval > 24h
    total_intervals_24h_plus = 0  # Total count of intervals > 24h
    
    # Statistics for intervals < 24 hours
    intervals_below_24h = []  # List of (filename, interval_value) for intervals < 24h
    
    for idx, npz_file in enumerate(npz_files, 1):
        try:
            data = np.load(npz_file, allow_pickle=True)
            
            if 'time_interval' not in data:
                continue
            
            time_intervals = data['time_interval']
            
            if len(time_intervals) == 0:
                continue
            
            # Get maximum time interval for this file
            max_interval = np.max(time_intervals)
            max_intervals.append(max_interval)
            
            # Track files with maximum values (for reporting top values)
            files_with_max.append((npz_file.stem, max_interval))
            
            # Count intervals > 24 hours
            intervals_24h_plus = np.sum(time_intervals > threshold_24h)
            if intervals_24h_plus > 0:
                files_with_24h_plus.append((npz_file.stem, intervals_24h_plus, max_interval))
                total_intervals_24h_plus += intervals_24h_plus
            
            # Collect intervals < 24 hours
            intervals_below_24h_mask = time_intervals < threshold_24h
            intervals_below_24h_values = time_intervals[intervals_below_24h_mask]
            for interval_val in intervals_below_24h_values:
                intervals_below_24h.append((npz_file.stem, interval_val))
            
            # Progress update every 1000 files
            if idx % 1000 == 0:
                current_max = max(max_intervals) if max_intervals else 0
                print(f"Progress: {idx:,}/{len(npz_files):,} files processed, "
                      f"current max: {current_max:.2f} seconds, "
                      f"files with >24h: {len(files_with_24h_plus):,}, "
                      f"total >24h intervals: {total_intervals_24h_plus:,}")
        
        except Exception as e:
            error_count += 1
            if error_count <= 10:  # Only print first 10 errors
                print(f"  Error reading {npz_file.name}: {e}")
            continue
    
    print("-" * 60)
    
    if not max_intervals:
        print("\nError: No valid time_interval data found")
        return
    
    # Calculate statistics
    overall_max = max(max_intervals)
    overall_min = min(max_intervals)
    overall_mean = np.mean(max_intervals)
    overall_median = np.median(max_intervals)
    
    # Find files with maximum values
    files_with_max.sort(key=lambda x: x[1], reverse=True)
    top_files = files_with_max[:10]
    
    print("\n" + "=" * 60)
    print("Results")
    print("=" * 60)
    print(f"\nTotal files processed: {len(max_intervals):,}")
    print(f"Files with errors: {error_count}")
    
    print(f"\nMaximum time_interval statistics:")
    print(f"  - Overall Maximum: {overall_max:.6f} seconds")
    print(f"  - Overall Minimum: {overall_min:.6f} seconds")
    print(f"  - Mean: {overall_mean:.6f} seconds")
    print(f"  - Median: {overall_median:.6f} seconds")
    
    # Convert to hours, minutes, seconds for readability
    max_hours = int(overall_max // 3600)
    max_minutes = int((overall_max % 3600) // 60)
    max_seconds = overall_max % 60
    
    print(f"\nMaximum time interval breakdown:")
    print(f"  - {overall_max:.6f} seconds")
    print(f"  - {max_hours} hours, {max_minutes} minutes, {max_seconds:.2f} seconds")
    
    print(f"\nTop 10 files with maximum time_interval:")
    for i, (filename, max_val) in enumerate(top_files, 1):
        hours = int(max_val // 3600)
        minutes = int((max_val % 3600) // 60)
        seconds = max_val % 60
        print(f"  {i:2d}. {filename}: {max_val:.6f} seconds ({hours}h {minutes}m {seconds:.2f}s)")
    
    # Statistics for intervals > 24 hours
    print(f"\n" + "=" * 60)
    print("Intervals > 24 Hours Statistics")
    print("=" * 60)
    print(f"\nFiles with at least one interval > 24 hours: {len(files_with_24h_plus):,}")
    print(f"Total intervals > 24 hours: {total_intervals_24h_plus:,}")
    
    if files_with_24h_plus:
        # Sort by number of intervals > 24h (descending)
        files_with_24h_plus.sort(key=lambda x: x[1], reverse=True)
        
        print(f"\nTop 10 files with most intervals > 24 hours:")
        for i, (filename, count, max_val) in enumerate(files_with_24h_plus[:10], 1):
            hours = int(max_val // 3600)
            minutes = int((max_val % 3600) // 60)
            seconds = max_val % 60
            print(f"  {i:2d}. {filename}: {count:,} intervals > 24h, max: {max_val:.2f}s ({hours}h {minutes}m {seconds:.2f}s)")
    
    # Statistics for intervals < 24 hours
    print(f"\n" + "=" * 60)
    print("Intervals < 24 Hours Statistics")
    print("=" * 60)
    
    if intervals_below_24h:
        # Sort by interval value (descending)
        intervals_below_24h.sort(key=lambda x: x[1], reverse=True)
        
        max_below_24h = intervals_below_24h[0][1]
        total_below_24h = len(intervals_below_24h)
        
        print(f"\nTotal intervals < 24 hours: {total_below_24h:,}")
        print(f"Maximum interval < 24 hours: {max_below_24h:.6f} seconds")
        
        # Convert to hours, minutes, seconds
        max_hours = int(max_below_24h // 3600)
        max_minutes = int((max_below_24h % 3600) // 60)
        max_seconds = max_below_24h % 60
        print(f"  - {max_hours} hours, {max_minutes} minutes, {max_seconds:.2f} seconds")
        
        # Get top intervals (remove duplicates by filename, keep max for each file)
        seen_files = {}
        for filename, interval_val in intervals_below_24h:
            if filename not in seen_files or interval_val > seen_files[filename]:
                seen_files[filename] = interval_val
        
        # Sort by value
        top_files_below_24h = sorted(seen_files.items(), key=lambda x: x[1], reverse=True)
        
        print(f"\nTop 20 files with maximum intervals < 24 hours:")
        for i, (filename, interval_val) in enumerate(top_files_below_24h[:20], 1):
            hours = int(interval_val // 3600)
            minutes = int((interval_val % 3600) // 60)
            seconds = interval_val % 60
            print(f"  {i:2d}. {filename}: {interval_val:.6f} seconds ({hours}h {minutes}m {seconds:.2f}s)")
    else:
        print("\nNo intervals < 24 hours found")
    
    print("\n" + "=" * 60)
    
    return overall_max


def main():
    npz_dir = r"F:\Datasets\AIS_data\data_MMSI_match\tb_npz"
    
    print("=" * 60)
    print("Time Interval Maximum Value Checker")
    print("=" * 60)
    print(f"\nNPZ directory: {npz_dir}\n")
    
    max_value = check_max_time_interval(npz_dir)
    
    if max_value is not None:
        print(f"\nFinal Answer: Maximum time_interval = {max_value:.6f} seconds")
        print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

