import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter

def analyze_ships_with_long_intervals(npz_dir, output_dir):
    """
    Analyze ship type distribution for ships with intervals > 24 hours
    
    Parameters:
        npz_dir: Directory containing NPZ files
        output_dir: Output directory for reports and visualizations
    """
    npz_path = Path(npz_dir)
    output_path = Path(output_dir)
    
    if not npz_path.exists():
        print(f"Error: Directory not found: {npz_dir}")
        return
    
    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all NPZ files
    npz_files = sorted([f for f in npz_path.glob("*.npz")])
    
    if not npz_files:
        print(f"Error: No NPZ files found in {npz_dir}")
        return
    
    print("=" * 60)
    print("Analyzing Ships with Intervals > 24 Hours")
    print("=" * 60)
    print(f"\nFound {len(npz_files):,} NPZ files\n")
    print("Processing files...")
    print("-" * 60)
    
    threshold_24h = 24 * 3600  # 24 hours in seconds
    
    # Collect ships with intervals > 24h
    ships_with_long_intervals = []
    sub_type_counter = Counter()
    type_counter = Counter()
    
    error_count = 0
    
    for idx, npz_file in enumerate(npz_files, 1):
        try:
            data = np.load(npz_file, allow_pickle=True)
            
            if 'time_interval' not in data or 'type' not in data or 'sub_type' not in data:
                continue
            
            time_intervals = data['time_interval']
            
            if len(time_intervals) == 0:
                continue
            
            # Check if has interval > 24h (skip first interval which is always 0)
            if len(time_intervals) > 1:
                intervals = time_intervals[1:]
            else:
                intervals = time_intervals
            
            has_long_interval = np.any(intervals >= threshold_24h)
            
            if has_long_interval:
                mmsi = npz_file.stem
                ship_type = int(data['type'])
                sub_type = int(data['sub_type'])
                max_interval = np.max(intervals)
                
                ships_with_long_intervals.append({
                    'mmsi': mmsi,
                    'type': ship_type,
                    'sub_type': sub_type,
                    'max_interval': max_interval
                })
                
                sub_type_counter[sub_type] += 1
                type_counter[ship_type] += 1
            
            # Progress update every 1000 files
            if idx % 1000 == 0:
                print(f"Progress: {idx:,}/{len(npz_files):,} files processed, "
                      f"ships with >24h: {len(ships_with_long_intervals):,}")
        
        except Exception as e:
            error_count += 1
            if error_count <= 10:
                print(f"  Error reading {npz_file.name}: {e}")
            continue
    
    print("-" * 60)
    
    if not ships_with_long_intervals:
        print("\nNo ships found with intervals > 24 hours")
        return
    
    print(f"\nFound {len(ships_with_long_intervals):,} ships with intervals > 24 hours")
    
    # Generate report
    generate_report(ships_with_long_intervals, sub_type_counter, type_counter,
                   len(npz_files), error_count, output_path)
    
    # Generate visualizations
    generate_visualizations(ships_with_long_intervals, sub_type_counter, type_counter, output_path)
    
    print("\n" + "=" * 60)
    print("Analysis completed!")
    print("=" * 60)
    print(f"Output directory: {output_path}")
    print("=" * 60 + "\n")


def generate_report(ships_with_long_intervals, sub_type_counter, type_counter,
                   total_files, error_count, output_path):
    """
    Generate text report
    """
    report_file = output_path / "ships_with_long_intervals_type_distribution.txt"
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("Ship Type Distribution Analysis\n")
        f.write("Ships with Intervals > 24 Hours\n")
        f.write("=" * 60 + "\n\n")
        
        # Basic statistics
        f.write("Basic Statistics\n")
        f.write("-" * 60 + "\n")
        f.write(f"Total files processed: {total_files:,}\n")
        f.write(f"Files with errors: {error_count}\n")
        f.write(f"Ships with intervals > 24 hours: {len(ships_with_long_intervals):,}\n")
        f.write(f"Percentage of total ships: {len(ships_with_long_intervals)/total_files*100:.2f}%\n\n")
        
        # Type distribution (major category)
        f.write("Type Distribution (Major Category - First Digit)\n")
        f.write("-" * 60 + "\n")
        sorted_types = sorted(type_counter.items())
        for type_code, count in sorted_types:
            percentage = (count / len(ships_with_long_intervals)) * 100
            f.write(f"Type {type_code}xx: {count:>4,} ships ({percentage:>6.2f}%)\n")
        f.write("\n")
        
        # Sub-type distribution
        f.write("Sub-Type Distribution (3-Digit Code)\n")
        f.write("-" * 60 + "\n")
        sorted_sub_types = sorted(sub_type_counter.items())
        for sub_type_code, count in sorted_sub_types:
            percentage = (count / len(ships_with_long_intervals)) * 100
            f.write(f"Sub-Type {sub_type_code:03d}: {count:>4,} ships ({percentage:>6.2f}%)\n")
        f.write("\n")
        
        # Top 20 ships by maximum interval
        f.write("Top 20 Ships by Maximum Interval\n")
        f.write("-" * 60 + "\n")
        sorted_ships = sorted(ships_with_long_intervals, key=lambda x: x['max_interval'], reverse=True)
        f.write(f"{'Rank':<6} {'MMSI':<15} {'Type':<6} {'Sub-Type':<10} {'Max Interval (hours)':<20}\n")
        f.write("-" * 60 + "\n")
        for i, ship in enumerate(sorted_ships[:20], 1):
            hours = ship['max_interval'] / 3600
            f.write(f"{i:<6} {ship['mmsi']:<15} {ship['type']:<6} {ship['sub_type']:<10} {hours:>19.2f}\n")
        f.write("\n")
        
        # Statistics by type
        f.write("Statistics by Type (Major Category)\n")
        f.write("-" * 60 + "\n")
        type_stats = {}
        for ship in ships_with_long_intervals:
            type_code = ship['type']
            if type_code not in type_stats:
                type_stats[type_code] = []
            type_stats[type_code].append(ship['max_interval'])
        
        for type_code in sorted(type_stats.keys()):
            intervals = type_stats[type_code]
            f.write(f"\nType {type_code}xx:\n")
            f.write(f"  Count: {len(intervals):,}\n")
            f.write(f"  Max interval: {np.max(intervals)/3600:.2f} hours\n")
            f.write(f"  Mean interval: {np.mean(intervals)/3600:.2f} hours\n")
            f.write(f"  Median interval: {np.median(intervals)/3600:.2f} hours\n")
    
    print(f"  Report saved: {report_file}")


def generate_visualizations(ships_with_long_intervals, sub_type_counter, type_counter, output_path):
    """
    Generate visualization charts
    """
    fig = plt.figure(figsize=(20, 12))
    
    # 1. Type distribution (pie chart)
    ax1 = plt.subplot(2, 2, 1)
    sorted_types = sorted(type_counter.items())
    types = [f"Type {t[0]}xx" for t in sorted_types]
    counts = [t[1] for t in sorted_types]
    colors = plt.cm.Set3(np.linspace(0, 1, len(types)))
    ax1.pie(counts, labels=types, autopct='%1.1f%%', startangle=90, colors=colors)
    ax1.set_title('Type Distribution (Major Category)', fontsize=14, fontweight='bold')
    
    # 2. Type distribution (bar chart)
    ax2 = plt.subplot(2, 2, 2)
    ax2.bar(types, counts, color=colors, edgecolor='black', alpha=0.7)
    ax2.set_xlabel('Type (Major Category)', fontsize=12)
    ax2.set_ylabel('Number of Ships', fontsize=12)
    ax2.set_title('Type Distribution (Bar Chart)', fontsize=14, fontweight='bold')
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for i, (bar_type, count) in enumerate(zip(types, counts)):
        ax2.text(i, count, str(count), ha='center', va='bottom', fontsize=10)
    
    # 3. Sub-type distribution (top 20)
    ax3 = plt.subplot(2, 2, 3)
    sorted_sub_types = sorted(sub_type_counter.items(), key=lambda x: x[1], reverse=True)[:20]
    sub_types = [f"{t[0]:03d}" for t in sorted_sub_types]
    sub_counts = [t[1] for t in sorted_sub_types]
    ax3.barh(sub_types, sub_counts, edgecolor='black', alpha=0.7)
    ax3.set_xlabel('Number of Ships', fontsize=12)
    ax3.set_ylabel('Sub-Type Code', fontsize=12)
    ax3.set_title('Top 20 Sub-Type Distribution', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for i, count in enumerate(sub_counts):
        ax3.text(count, i, str(count), ha='left', va='center', fontsize=9)
    
    # 4. Maximum interval distribution by type
    ax4 = plt.subplot(2, 2, 4)
    type_intervals = {}
    for ship in ships_with_long_intervals:
        type_code = ship['type']
        if type_code not in type_intervals:
            type_intervals[type_code] = []
        type_intervals[type_code].append(ship['max_interval'] / 3600)  # Convert to hours
    
    # Create box plot
    type_labels = [f"Type {t}xx" for t in sorted(type_intervals.keys())]
    type_data = [type_intervals[t] for t in sorted(type_intervals.keys())]
    
    bp = ax4.boxplot(type_data, labels=type_labels, patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
        patch.set_alpha(0.7)
    
    ax4.set_xlabel('Type (Major Category)', fontsize=12)
    ax4.set_ylabel('Maximum Interval (hours)', fontsize=12)
    ax4.set_title('Maximum Interval Distribution by Type', fontsize=14, fontweight='bold')
    plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45, ha='right')
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.axhline(y=24, color='r', linestyle='--', linewidth=2, label='24 hours')
    ax4.legend()
    
    plt.tight_layout()
    
    output_file = output_path / "ships_with_long_intervals_type_distribution.png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  Visualization saved: {output_file}")


def main():
    npz_dir = r"F:\Datasets\AIS_data\data_MMSI_match\tb_npz"
    output_dir = r"E:\AIS\task1\analysis\time_interval"
    
    print("=" * 60)
    print("Ship Type Distribution Analysis Tool")
    print("Ships with Intervals > 24 Hours")
    print("=" * 60)
    print(f"\nNPZ directory: {npz_dir}")
    print(f"Output directory: {output_dir}\n")
    
    analyze_ships_with_long_intervals(npz_dir, output_dir)


if __name__ == "__main__":
    main()










