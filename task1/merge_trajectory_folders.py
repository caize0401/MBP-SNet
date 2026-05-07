import csv
import os
from pathlib import Path
from collections import defaultdict

def merge_csv_files(input_files, output_file):
    """
    Merge multiple CSV files into one, keeping header from first file
    
    Parameters:
        input_files: List of CSV file paths (in order)
        output_file: Output CSV file path
    """
    if not input_files:
        return False
    
    header = None
    total_rows = 0
    
    try:
        with open(output_file, 'w', encoding='utf-8', newline='') as out_f:
            writer = None
            
            for input_file in input_files:
                if not input_file.exists():
                    print(f"  Warning: File not found: {input_file.name}")
                    continue
                
                try:
                    with open(input_file, 'r', encoding='utf-8', newline='') as in_f:
                        reader = csv.reader(in_f)
                        
                        # Read header from first file
                        if header is None:
                            try:
                                header = next(reader)
                                writer = csv.writer(out_f)
                                writer.writerow(header)
                            except StopIteration:
                                print(f"  Warning: Empty file: {input_file.name}")
                                continue
                        else:
                            # Skip header in subsequent files
                            try:
                                file_header = next(reader)
                                # Verify header matches
                                if file_header != header:
                                    print(f"  Warning: Header mismatch in {input_file.name}, skipping")
                                    continue
                            except StopIteration:
                                print(f"  Warning: Empty file: {input_file.name}")
                                continue
                        
                        # Write all data rows
                        file_rows = 0
                        for row in reader:
                            if len(row) == len(header):  # Ensure row matches header length
                                writer.writerow(row)
                                file_rows += 1
                            else:
                                print(f"  Warning: Row length mismatch in {input_file.name}, skipping row")
                        
                        total_rows += file_rows
                        print(f"    Merged {file_rows:,} rows from {input_file.name}")
                
                except Exception as e:
                    print(f"  Error processing {input_file.name}: {e}")
                    continue
        
        return True
    
    except Exception as e:
        print(f"  Error writing output file {output_file}: {e}")
        import traceback
        traceback.print_exc()
        return False


def merge_trajectory_folders(base_path):
    """
    Merge trajectory CSV files from three subfolders into one summary folder
    
    Parameters:
        base_path: Base directory path containing the subfolders
    """
    base = Path(base_path)
    
    if not base.exists():
        print(f"Error: Path does not exist: {base_path}")
        return
    
    # Define subfolders in date order (0101 -> 0102 -> 0103)
    subfolders = ['tb20190101', 'tb20190102', 'tb20190103']
    
    # Verify all subfolders exist
    existing_folders = []
    for folder_name in subfolders:
        folder_path = base / folder_name
        if folder_path.exists() and folder_path.is_dir():
            existing_folders.append(folder_path)
        else:
            print(f"Warning: Folder not found: {folder_path}")
    
    if not existing_folders:
        print("Error: No valid subfolders found")
        return
    
    print(f"Found {len(existing_folders)} subfolders:")
    for folder in existing_folders:
        print(f"  - {folder.name}")
    print()
    
    # Collect all MMSI files from all folders
    mmsi_files = defaultdict(list)  # MMSI -> list of file paths in order
    
    for folder in existing_folders:
        print(f"Scanning folder: {folder.name}...")
        
        # Find all CSV files (excluding ship type CSV files)
        csv_files = [f for f in folder.glob("*.csv") 
                    if "船舶类型" not in f.name and "汇总" not in f.name]
        
        print(f"  Found {len(csv_files)} CSV files")
        
        for csv_file in csv_files:
            # Extract MMSI from filename (assuming format: MMSI.csv)
            mmsi = csv_file.stem.strip()
            
            if mmsi:
                mmsi_files[mmsi].append(csv_file)
        
        print(f"  Collected files for {len([m for m, files in mmsi_files.items() if any(f.parent == folder for f in files)])} unique MMSIs\n")
    
    print(f"Total unique MMSIs: {len(mmsi_files):,}")
    
    # Count how many MMSIs appear in multiple folders
    multi_folder_count = sum(1 for files in mmsi_files.values() if len(files) > 1)
    print(f"MMSIs appearing in multiple folders: {multi_folder_count:,}\n")
    
    # Create output folder
    output_folder = base / "tb_summary"
    output_folder.mkdir(parents=True, exist_ok=True)
    print(f"Output folder: {output_folder}\n")
    
    # Merge files for each MMSI
    print("Merging files...")
    print("-" * 60)
    
    merged_count = 0
    single_file_count = 0
    error_count = 0
    
    for idx, (mmsi, files) in enumerate(mmsi_files.items(), 1):
        # Sort files by folder order (maintain date order)
        files_sorted = sorted(files, key=lambda f: f.parent.name)
        
        output_file = output_folder / f"{mmsi}.csv"
        
        if len(files_sorted) == 1:
            # Single file: just copy it
            try:
                import shutil
                shutil.copy2(files_sorted[0], output_file)
                single_file_count += 1
            except Exception as e:
                print(f"  Error copying {mmsi}.csv: {e}")
                error_count += 1
        else:
            # Multiple files: merge them
            print(f"[{idx}/{len(mmsi_files)}] Merging {mmsi}.csv ({len(files_sorted)} files)...")
            if merge_csv_files(files_sorted, output_file):
                merged_count += 1
            else:
                error_count += 1
        
        # Progress update every 1000 files
        if idx % 1000 == 0:
            print(f"\nProgress: {idx:,}/{len(mmsi_files):,} MMSIs processed...\n")
    
    print("-" * 60)
    print("\nMerge completed!")
    print("=" * 60)
    print(f"Total MMSIs: {len(mmsi_files):,}")
    print(f"  - Single file (copied): {single_file_count:,}")
    print(f"  - Multiple files (merged): {merged_count:,}")
    print(f"  - Errors: {error_count:,}")
    print(f"\nOutput folder: {output_folder}")
    print("=" * 60 + "\n")


def main():
    base_path = r"F:\Datasets\AIS_data\data_MMSI_match"
    
    print("=" * 60)
    print("Trajectory Folders Merge Tool")
    print("=" * 60)
    print(f"\nBase path: {base_path}\n")
    
    merge_trajectory_folders(base_path)


if __name__ == "__main__":
    main()











