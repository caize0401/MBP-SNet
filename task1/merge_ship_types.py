import csv
from pathlib import Path
from collections import OrderedDict

def read_ship_types_csv(csv_file):
    """
    Read ship types CSV file
    
    Parameters:
        csv_file: Path to CSV file
    
    Returns:
        ship_dict: Dictionary mapping MMSI -> {'SHIP_MMSI': mmsi, 'SHIP_TYPE_CODE': code}
    """
    ship_dict = {}
    
    if not csv_file.exists():
        print(f"Warning: File not found: {csv_file}")
        return ship_dict
    
    try:
        with open(csv_file, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            for row in reader:
                mmsi = str(row.get('SHIP_MMSI', '')).strip()
                code = str(row.get('SHIP_TYPE_CODE', '')).strip()
                if mmsi and code:
                    # Convert 9000/9001 to 901
                    if code == '9000' or code == '9001':
                        code = '901'
                    # Filter out 4-digit codes starting with 0 (reading errors)
                    if len(code) == 4 and code.startswith('0'):
                        continue
                    ship_dict[mmsi] = {'SHIP_MMSI': mmsi, 'SHIP_TYPE_CODE': code}
    except Exception as e:
        print(f"Error reading file {csv_file}: {e}")
        return ship_dict
    
    return ship_dict


def merge_ship_types(base_path):
    """
    Merge ship types from multiple CSV files and deduplicate by MMSI
    
    Parameters:
        base_path: Base directory path containing the CSV files
    """
    base = Path(base_path)
    
    if not base.exists():
        print(f"Error: Path does not exist: {base_path}")
        return
    
    # Find all ship type CSV files (excluding the merged result file)
    csv_files = sorted([f for f in base.glob("*船舶类型.csv") 
                       if f.name != "汇总船舶类型.csv"])
    
    if len(csv_files) == 0:
        print(f"Error: No ship type CSV files found in {base_path}")
        return
    
    print(f"Found {len(csv_files)} CSV files:")
    for csv_file in csv_files:
        print(f"  - {csv_file.name}")
    print()
    
    # Merge all ship types (deduplicate by MMSI, keep first occurrence)
    merged_ships = OrderedDict()
    total_read = 0
    
    for csv_file in csv_files:
        print(f"Reading: {csv_file.name}...")
        ship_dict = read_ship_types_csv(csv_file)
        total_read += len(ship_dict)
        
        # Add ships to merged dictionary (only if MMSI doesn't exist)
        for mmsi, ship_info in ship_dict.items():
            if mmsi not in merged_ships:
                merged_ships[mmsi] = ship_info
        
        print(f"  Read {len(ship_dict):,} ships, {len(merged_ships):,} unique ships after merge\n")
    
    print(f"Total ships read: {total_read:,}")
    print(f"Unique ships (after deduplication): {len(merged_ships):,}")
    print()
    
    # Save merged result
    output_file = base / "汇总船舶类型.csv"
    print(f"Saving merged result to: {output_file}")
    
    try:
        with open(output_file, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['SHIP_MMSI', 'SHIP_TYPE_CODE'])
            writer.writeheader()
            
            # Sort by MMSI before writing
            sorted_ships = sorted(merged_ships.items(), key=lambda x: int(x[0]) if x[0].isdigit() else 0)
            for mmsi, ship_info in sorted_ships:
                writer.writerow(ship_info)
        
        print(f"  ✓ Successfully saved {len(merged_ships):,} ships")
        print(f"  Output file: {output_file}")
    except Exception as e:
        print(f"  ✗ Error saving file: {e}")
        import traceback
        traceback.print_exc()


def main():
    base_path = r"F:\Datasets\AIS_data\data_MMSI_match"
    
    print("="*60)
    print("Ship Types Merge Tool")
    print("="*60)
    print(f"\nBase path: {base_path}\n")
    
    merge_ship_types(base_path)
    
    print("\n" + "="*60)
    print("Merge completed!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()











