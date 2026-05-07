import csv
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
import numpy as np

def read_ship_types(folder_path):
    """
    Read ship types CSV file in the folder
    
    Parameters:
        folder_path: Folder path
    
    Returns:
        ship_data: List, each element is {'SHIP_MMSI': mmsi, 'SHIP_TYPE_CODE': code}
    """
    csv_file = Path(folder_path) / "船舶类型.csv"
    
    if not csv_file.exists():
        print(f"Warning: File not found: {csv_file}")
        return []
    
    ship_data = []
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
                    ship_data.append({'SHIP_MMSI': mmsi, 'SHIP_TYPE_CODE': code})
    except Exception as e:
        print(f"Error reading file {csv_file}: {e}")
        return []
    
    return ship_data


def count_csv_lines(csv_file):
    """
    Count lines in a CSV file (excluding header) using streaming read
    
    Parameters:
        csv_file: Path to CSV file
    
    Returns:
        line_count: Number of data lines (excluding header)
    """
    try:
        line_count = 0
        with open(csv_file, 'r', encoding='utf-8', newline='') as f:
            reader = csv.reader(f)
            # Skip header
            try:
                next(reader)
            except StopIteration:
                return 0
            # Count data lines
            for row in reader:
                line_count += 1
        return line_count
    except Exception as e:
        print(f"Warning: Error counting lines in {csv_file}: {e}")
        return 0


def get_category(code):
    """
    Get ship type category (first digit)
    
    Parameters:
        code: Ship type code (3-digit string)
    
    Returns:
        Category code (first digit)
    """
    if code and len(code) >= 1:
        return code[0]
    return '0'


def count_trajectory_lines(folder_path):
    """
    Count trajectory lines for each MMSI in the folder
    
    Parameters:
        folder_path: Folder path containing MMSI CSV files
    
    Returns:
        mmsi_line_counts: Dictionary mapping MMSI -> line count
    """
    folder = Path(folder_path)
    mmsi_line_counts = {}
    
    # Find all CSV files (excluding "船舶类型.csv")
    csv_files = [f for f in folder.glob("*.csv") if f.name != "船舶类型.csv"]
    
    print(f"  Found {len(csv_files)} CSV files, counting lines...")
    
    for idx, csv_file in enumerate(csv_files, 1):
        # Extract MMSI from filename (assuming format: MMSI.csv)
        mmsi = csv_file.stem.strip()
        
        if mmsi:
            line_count = count_csv_lines(csv_file)
            mmsi_line_counts[mmsi] = line_count
        
        # Progress update every 1000 files
        if idx % 1000 == 0:
            print(f"    Processed {idx}/{len(csv_files)} files...")
    
    return mmsi_line_counts


def analyze_folder(folder_path, folder_name):
    """
    Analyze trajectory lines for a single folder
    
    Parameters:
        folder_path: Folder path
        folder_name: Folder name
    
    Returns:
        type_line_counts: Dictionary mapping type code -> total lines
        category_line_counts: Dictionary mapping category -> total lines
        threshold_stats: Dictionary with threshold statistics
        mmsi_data: Dictionary mapping MMSI -> {'type': code, 'lines': count}
    """
    print(f"Analyzing folder: {folder_name}...")
    
    # Read ship types
    ship_data = read_ship_types(folder_path)
    print(f"  Found {len(ship_data)} ships in type file")
    
    # Create MMSI -> type mapping
    mmsi_to_type = {item['SHIP_MMSI']: item['SHIP_TYPE_CODE'] for item in ship_data}
    
    # Count trajectory lines for each MMSI
    mmsi_line_counts = count_trajectory_lines(folder_path)
    
    # Combine MMSI data with type and line counts
    mmsi_data = {}
    type_line_counts = defaultdict(int)
    category_line_counts = defaultdict(int)
    
    for mmsi, line_count in mmsi_line_counts.items():
        ship_type = mmsi_to_type.get(mmsi, 'Unknown')
        mmsi_data[mmsi] = {'type': ship_type, 'lines': line_count}
        
        if ship_type != 'Unknown':
            type_line_counts[ship_type] += line_count
            category = get_category(ship_type)
            category_line_counts[category] += line_count
    
    # Threshold statistics
    thresholds = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    threshold_stats = {}
    for threshold in thresholds:
        count = sum(1 for data in mmsi_data.values() if data['lines'] >= threshold)
        threshold_stats[threshold] = count
    
    print(f"  Completed: {len(mmsi_data)} ships analyzed\n")
    
    return dict(type_line_counts), dict(category_line_counts), threshold_stats, mmsi_data


def analyze_all_folders(base_path):
    """
    Analyze all folders and generate statistics report
    
    Parameters:
        base_path: Base path
    """
    base = Path(base_path)
    
    if not base.exists():
        print(f"Error: Path does not exist: {base_path}")
        return
    
    # Get all subfolders
    subfolders = [f for f in base.iterdir() if f.is_dir()]
    
    if len(subfolders) != 3:
        print(f"Warning: Found {len(subfolders)} subfolders, expected 3")
    
    print(f"Found {len(subfolders)} subfolders\n")
    
    # Store statistics for each folder
    folder_stats = {}
    all_mmsi_data = {}  # For overall statistics, key is MMSI, value is {'type': code, 'lines': accumulated_count}
    unique_mmsi_set = set()  # For counting unique ships (deduplicated)
    
    # Analyze each folder
    for folder in subfolders:
        folder_name = folder.name
        type_line_counts, category_line_counts, threshold_stats, mmsi_data = analyze_folder(folder, folder_name)
        
        folder_stats[folder_name] = {
            'type_line_counts': type_line_counts,
            'category_line_counts': category_line_counts,
            'threshold_stats': threshold_stats,
            'mmsi_data': mmsi_data
        }
        
        # Collect all MMSI data (for overall statistics)
        # Accumulate line counts for ships that appear in multiple folders
        for mmsi, data in mmsi_data.items():
            unique_mmsi_set.add(mmsi)  # Track unique MMSI for ship count
            if mmsi not in all_mmsi_data:
                # First time seeing this MMSI
                all_mmsi_data[mmsi] = {'type': data['type'], 'lines': data['lines']}
            else:
                # MMSI already exists, accumulate line count
                all_mmsi_data[mmsi]['lines'] += data['lines']
    
    # Overall statistics
    # Ship count: deduplicated by MMSI
    # Line counts: accumulated (not deduplicated)
    print("Generating overall statistics (ship count deduplicated by MMSI, line counts accumulated)...")
    overall_type_line_counts = defaultdict(int)
    overall_category_line_counts = defaultdict(int)
    
    for mmsi, data in all_mmsi_data.items():
        ship_type = data['type']
        line_count = data['lines']  # This is already accumulated
        if ship_type != 'Unknown':
            overall_type_line_counts[ship_type] += line_count
            category = get_category(ship_type)
            overall_category_line_counts[category] += line_count
    
    # Overall threshold statistics (based on accumulated line counts)
    overall_threshold_stats = {}
    thresholds = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    for threshold in thresholds:
        count = sum(1 for data in all_mmsi_data.values() if data['lines'] >= threshold)
        overall_threshold_stats[threshold] = count
    
    # Create output directory
    output_dir = Path(r"E:\AIS\task1\analysis\match_lines")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate reports and visualizations
    generate_reports(folder_stats, dict(overall_type_line_counts), dict(overall_category_line_counts), 
                     overall_threshold_stats, len(unique_mmsi_set), output_dir)
    generate_visualizations(folder_stats, dict(overall_type_line_counts), dict(overall_category_line_counts),
                           overall_threshold_stats, output_dir)
    
    print(f"\nAll results saved to: {output_dir}")


def generate_reports(folder_stats, overall_type_line_counts, overall_category_line_counts,
                     overall_threshold_stats, overall_total_ships, output_dir):
    """
    Generate text statistics report
    """
    report_file = output_dir / "trajectory_line_analysis_report.txt"
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("AIS Trajectory Line Count Analysis Report\n")
        f.write("="*60 + "\n\n")
        
        # Statistics for each folder
        for folder_name, stats in folder_stats.items():
            f.write(f"[{folder_name}]\n")
            f.write("-"*60 + "\n")
            f.write(f"Total Ships: {len(stats['mmsi_data']):,}\n\n")
            
            # Type distribution
            f.write("Type Distribution (SHIP_TYPE_CODE) - Total Lines:\n")
            sorted_types = sorted(stats['type_line_counts'].items(), 
                                key=lambda x: int(x[0]) if x[0].isdigit() else 999)
            for code, lines in sorted_types:
                f.write(f"  {code}: {lines:,} lines\n")
            
            f.write("\nCategory Distribution (First Digit) - Total Lines:\n")
            sorted_cats = sorted(stats['category_line_counts'].items())
            for cat, lines in sorted_cats:
                f.write(f"  {cat}xx: {lines:,} lines\n")
            
            f.write("\nThreshold Statistics (Number of Ships):\n")
            for threshold in sorted(stats['threshold_stats'].keys()):
                count = stats['threshold_stats'][threshold]
                f.write(f"  >= {threshold} lines: {count:,} ships\n")
            
            f.write("\n" + "="*60 + "\n\n")
        
        # Overall statistics
        f.write("[Overall Statistics (Deduplicated by MMSI)]\n")
        f.write("-"*60 + "\n")
        f.write(f"Total Ships (Deduplicated): {overall_total_ships:,}\n\n")
        
        f.write("Type Distribution (SHIP_TYPE_CODE) - Total Lines:\n")
        sorted_types = sorted(overall_type_line_counts.items(),
                            key=lambda x: int(x[0]) if x[0].isdigit() else 999)
        for code, lines in sorted_types:
            f.write(f"  {code}: {lines:,} lines\n")
        
        f.write("\nCategory Distribution (First Digit) - Total Lines:\n")
        sorted_cats = sorted(overall_category_line_counts.items())
        for cat, lines in sorted_cats:
            f.write(f"  {cat}xx: {lines:,} lines\n")
        
        f.write("\nThreshold Statistics (Number of Ships):\n")
        for threshold in sorted(overall_threshold_stats.keys()):
            count = overall_threshold_stats[threshold]
            f.write(f"  >= {threshold} lines: {count:,} ships\n")
    
    print(f"  Statistics report saved: {report_file}")


def generate_visualizations(folder_stats, overall_type_line_counts, overall_category_line_counts,
                           overall_threshold_stats, output_dir):
    """
    Generate visualization charts
    """
    fig = plt.figure(figsize=(20, 16))
    
    # 1. Type line counts comparison by folder (bar chart)
    ax1 = plt.subplot(3, 2, 1)
    # Get all types from all folders
    all_types = set()
    for stats in folder_stats.values():
        all_types.update(stats['type_line_counts'].keys())
    sorted_types = sorted(all_types, key=lambda x: int(x) if x.isdigit() else 999)[:20]  # Top 20
    
    x = np.arange(len(sorted_types))
    width = 0.25
    for idx, (folder_name, stats) in enumerate(folder_stats.items()):
        counts = [stats['type_line_counts'].get(t, 0) for t in sorted_types]
        ax1.bar(x + idx*width, counts, width, label=folder_name)
    
    ax1.set_xlabel('Ship Type Code', fontsize=12)
    ax1.set_ylabel('Total Lines', fontsize=12)
    ax1.set_title('Type Line Counts Comparison by Folder (Top 20)', fontsize=14, fontweight='bold')
    ax1.set_xticks(x + width)
    ax1.set_xticklabels(sorted_types, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 2. Category line counts comparison by folder (bar chart)
    ax2 = plt.subplot(3, 2, 2)
    categories = sorted(set([cat for stats in folder_stats.values() 
                            for cat in stats['category_line_counts'].keys()]))
    x = np.arange(len(categories))
    width = 0.25
    for idx, (folder_name, stats) in enumerate(folder_stats.items()):
        counts = [stats['category_line_counts'].get(cat, 0) for cat in categories]
        ax2.bar(x + idx*width, counts, width, label=folder_name)
    
    ax2.set_xlabel('Category (First Digit)', fontsize=12)
    ax2.set_ylabel('Total Lines', fontsize=12)
    ax2.set_title('Category Line Counts Comparison by Folder', fontsize=14, fontweight='bold')
    ax2.set_xticks(x + width)
    ax2.set_xticklabels([f'{cat}xx' for cat in categories])
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. Overall type line counts distribution (bar chart)
    ax3 = plt.subplot(3, 2, 3)
    sorted_types = sorted(overall_type_line_counts.items(),
                        key=lambda x: int(x[0]) if x[0].isdigit() else 999)[:20]
    types = [x[0] for x in sorted_types]
    counts = [x[1] for x in sorted_types]
    ax3.bar(types, counts, color='steelblue', alpha=0.7)
    ax3.set_xlabel('Ship Type Code', fontsize=12)
    ax3.set_ylabel('Total Lines (Deduplicated)', fontsize=12)
    ax3.set_title('Overall Type Line Counts Distribution (Top 20, Deduplicated)', fontsize=14, fontweight='bold')
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. Overall category line counts distribution (pie chart)
    ax4 = plt.subplot(3, 2, 4)
    sorted_cats = sorted(overall_category_line_counts.items())
    categories = [f'{cat}xx' for cat, _ in sorted_cats]
    counts = [count for _, count in sorted_cats]
    colors = plt.cm.Set3(np.linspace(0, 1, len(categories)))
    ax4.pie(counts, labels=categories, autopct='%1.1f%%', startangle=90, colors=colors)
    ax4.set_title('Overall Category Line Counts Distribution (Deduplicated)', fontsize=14, fontweight='bold')
    
    # 5. Threshold statistics comparison (bar chart)
    ax5 = plt.subplot(3, 2, (5, 6))
    thresholds = sorted(overall_threshold_stats.keys())
    x = np.arange(len(thresholds))
    width = 0.15
    
    # Overall threshold stats
    overall_counts = [overall_threshold_stats[t] for t in thresholds]
    ax5.bar(x - 2*width, overall_counts, width, label='Overall (Deduplicated)', color='steelblue', alpha=0.7)
    
    # Folder threshold stats
    for idx, (folder_name, stats) in enumerate(folder_stats.items()):
        counts = [stats['threshold_stats'].get(t, 0) for t in thresholds]
        ax5.bar(x + (idx-1)*width, counts, width, label=folder_name)
    
    ax5.set_xlabel('Line Count Threshold', fontsize=12)
    ax5.set_ylabel('Number of Ships', fontsize=12)
    ax5.set_title('Threshold Statistics Comparison', fontsize=14, fontweight='bold')
    ax5.set_xticks(x)
    ax5.set_xticklabels([f'>={t}' for t in thresholds])
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_dir / "trajectory_line_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  Visualization chart saved: {output_dir / 'trajectory_line_analysis.png'}")


def main():
    base_path = r"F:\Datasets\AIS_data\data_MMSI_match"
    
    print("="*60)
    print("AIS Trajectory Line Count Analysis Tool")
    print("="*60)
    print(f"\nAnalysis path: {base_path}\n")
    
    analyze_all_folders(base_path)
    
    print("\n" + "="*60)
    print("Analysis completed!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()

