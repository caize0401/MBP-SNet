import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter, defaultdict

def analyze_npz_record_length(npz_dir, output_dir):
    """
    Analyze record_length distribution and type distribution in NPZ files
    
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
    print("NPZ Record Length and Type Distribution Analysis")
    print("=" * 60)
    print(f"\nFound {len(npz_files):,} NPZ files\n")
    print("Processing files...")
    print("-" * 60)
    
    # Thresholds for record_length
    thresholds = [64, 128, 256, 512, 1024, 2048, 4096, 8192]
    
    # Collect data
    record_lengths = []
    type_distribution = Counter()
    type_by_threshold = defaultdict(lambda: Counter())  # threshold -> type -> count
    
    # Record length intervals
    record_length_intervals = defaultdict(int)  # interval -> count
    type_by_interval = defaultdict(lambda: Counter())  # interval -> type -> count
    
    error_count = 0
    
    for idx, npz_file in enumerate(npz_files, 1):
        try:
            data = np.load(npz_file, allow_pickle=True)
            
            if 'record_length' not in data or 'type' not in data:
                continue
            
            record_length = int(data['record_length'])
            ship_type = int(data['type'])
            
            record_lengths.append(record_length)
            type_distribution[ship_type] += 1
            
            # Count by thresholds
            for threshold in thresholds:
                if record_length >= threshold:
                    type_by_threshold[threshold][ship_type] += 1
            
            # Count by intervals
            if record_length < 64:
                interval = "<64"
            elif record_length < 128:
                interval = "64-127"
            elif record_length < 256:
                interval = "128-255"
            elif record_length < 512:
                interval = "256-511"
            elif record_length < 1024:
                interval = "512-1023"
            elif record_length < 2048:
                interval = "1024-2047"
            elif record_length < 4096:
                interval = "2048-4095"
            elif record_length < 8192:
                interval = "4096-8191"
            else:
                interval = ">=8192"
            
            record_length_intervals[interval] += 1
            type_by_interval[interval][ship_type] += 1
            
            # Progress update every 1000 files
            if idx % 1000 == 0:
                print(f"Progress: {idx:,}/{len(npz_files):,} files processed...")
        
        except Exception as e:
            error_count += 1
            if error_count <= 10:
                print(f"  Error reading {npz_file.name}: {e}")
            continue
    
    print("-" * 60)
    
    if not record_lengths:
        print("\nError: No valid data found")
        return
    
    # Generate report
    generate_report(record_lengths, type_distribution, type_by_threshold,
                   record_length_intervals, type_by_interval, thresholds,
                   len(npz_files), error_count, output_path)
    
    # Generate visualizations
    generate_visualizations(record_lengths, type_distribution, type_by_threshold,
                          record_length_intervals, type_by_interval, thresholds, output_path)
    
    print("\n" + "=" * 60)
    print("Analysis completed!")
    print("=" * 60)
    print(f"Output directory: {output_path}")
    print("=" * 60 + "\n")


def generate_report(record_lengths, type_distribution, type_by_threshold,
                   record_length_intervals, type_by_interval, thresholds,
                   total_files, error_count, output_path):
    """
    Generate text report
    """
    report_file = output_path / "record_length_type_distribution_report.txt"
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("NPZ Record Length and Type Distribution Analysis Report\n")
        f.write("=" * 60 + "\n\n")
        
        # Basic statistics
        f.write("Basic Statistics\n")
        f.write("-" * 60 + "\n")
        f.write(f"Total files processed: {total_files:,}\n")
        f.write(f"Files with errors: {error_count}\n")
        f.write(f"Valid files: {len(record_lengths):,}\n\n")
        
        # Record length statistics
        f.write("Record Length Statistics\n")
        f.write("-" * 60 + "\n")
        f.write(f"Minimum: {min(record_lengths):,}\n")
        f.write(f"Maximum: {max(record_lengths):,}\n")
        f.write(f"Mean: {np.mean(record_lengths):.2f}\n")
        f.write(f"Median: {np.median(record_lengths):.2f}\n")
        f.write(f"Standard Deviation: {np.std(record_lengths):.2f}\n\n")
        
        # Overall type distribution
        f.write("Overall Type Distribution (Major Category)\n")
        f.write("-" * 60 + "\n")
        sorted_types = sorted(type_distribution.items())
        for type_code, count in sorted_types:
            percentage = (count / len(record_lengths)) * 100
            f.write(f"Type {type_code}xx: {count:>6,} files ({percentage:>6.2f}%)\n")
        f.write("\n")
        
        # Record length intervals distribution
        f.write("Record Length Intervals Distribution\n")
        f.write("-" * 60 + "\n")
        interval_order = ["<64", "64-127", "128-255", "256-511", "512-1023", 
                         "1024-2047", "2048-4095", "4096-8191", ">=8192"]
        for interval in interval_order:
            if interval in record_length_intervals:
                count = record_length_intervals[interval]
                percentage = (count / len(record_lengths)) * 100
                f.write(f"{interval:15s}: {count:>6,} files ({percentage:>6.2f}%)\n")
        f.write("\n")
        
        # Type distribution by interval
        f.write("Type Distribution by Record Length Interval\n")
        f.write("-" * 60 + "\n")
        for interval in interval_order:
            if interval in type_by_interval:
                f.write(f"\n{interval}:\n")
                type_counts = type_by_interval[interval]
                sorted_type_counts = sorted(type_counts.items())
                for type_code, count in sorted_type_counts:
                    percentage = (count / record_length_intervals[interval]) * 100
                    f.write(f"  Type {type_code}xx: {count:>4,} files ({percentage:>6.2f}%)\n")
        f.write("\n")
        
        # Files by threshold
        f.write("Files with Record Length >= Threshold\n")
        f.write("-" * 60 + "\n")
        for threshold in thresholds:
            total_count = sum(type_by_threshold[threshold].values())
            percentage = (total_count / len(record_lengths)) * 100
            f.write(f"\n>= {threshold:,}:\n")
            f.write(f"  Total: {total_count:>6,} files ({percentage:>6.2f}%)\n")
            type_counts = type_by_threshold[threshold]
            sorted_type_counts = sorted(type_counts.items())
            for type_code, count in sorted_type_counts:
                type_percentage = (count / total_count) * 100 if total_count > 0 else 0
                f.write(f"    Type {type_code}xx: {count:>4,} files ({type_percentage:>6.2f}%)\n")
    
    print(f"  Report saved: {report_file}")


def generate_visualizations(record_lengths, type_distribution, type_by_threshold,
                          record_length_intervals, type_by_interval, thresholds, output_path):
    """
    Generate visualization charts
    """
    fig = plt.figure(figsize=(20, 16))
    
    # 1. Record length intervals distribution (bar chart)
    ax1 = plt.subplot(3, 2, 1)
    interval_order = ["<64", "64-127", "128-255", "256-511", "512-1023", 
                     "1024-2047", "2048-4095", "4096-8191", ">=8192"]
    intervals = [interval for interval in interval_order if interval in record_length_intervals]
    counts = [record_length_intervals[interval] for interval in intervals]
    bars = ax1.bar(intervals, counts, edgecolor='black', alpha=0.7)
    ax1.set_xlabel('Record Length Interval', fontsize=12)
    ax1.set_ylabel('Number of Files', fontsize=12)
    ax1.set_title('Record Length Intervals Distribution', fontsize=14, fontweight='bold')
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height):,}', ha='center', va='bottom', fontsize=9)
    
    # 2. Overall type distribution (pie chart)
    ax2 = plt.subplot(3, 2, 2)
    sorted_types = sorted(type_distribution.items())
    types = [f"Type {t[0]}xx" for t in sorted_types]
    type_counts = [t[1] for t in sorted_types]
    colors = plt.cm.Set3(np.linspace(0, 1, len(types)))
    ax2.pie(type_counts, labels=types, autopct='%1.1f%%', startangle=90, colors=colors)
    ax2.set_title('Overall Type Distribution', fontsize=14, fontweight='bold')
    
    # 3. Type distribution by threshold (stacked bar chart)
    ax3 = plt.subplot(3, 2, 3)
    type_codes = sorted(type_distribution.keys())
    x = np.arange(len(thresholds))
    width = 0.6
    
    # Prepare data for stacked bar chart
    bottom = np.zeros(len(thresholds))
    colors_map = plt.cm.Set3(np.linspace(0, 1, len(type_codes)))
    
    for i, type_code in enumerate(type_codes):
        counts = [type_by_threshold[threshold][type_code] for threshold in thresholds]
        ax3.bar(x, counts, width, bottom=bottom, label=f'Type {type_code}xx', 
               color=colors_map[i], alpha=0.7, edgecolor='black')
        bottom += counts
    
    ax3.set_xlabel('Threshold (Record Length >=)', fontsize=12)
    ax3.set_ylabel('Number of Files', fontsize=12)
    ax3.set_title('Type Distribution by Threshold', fontsize=14, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels([f'>={t}' for t in thresholds], rotation=45, ha='right')
    ax3.legend(loc='upper right', fontsize=9)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. Type distribution by threshold (percentage stacked bar chart)
    ax4 = plt.subplot(3, 2, 4)
    bottom_pct = np.zeros(len(thresholds))
    
    for i, type_code in enumerate(type_codes):
        counts = [type_by_threshold[threshold][type_code] for threshold in thresholds]
        totals = [sum(type_by_threshold[threshold].values()) for threshold in thresholds]
        percentages = [c/t*100 if t > 0 else 0 for c, t in zip(counts, totals)]
        ax4.bar(x, percentages, width, bottom=bottom_pct, label=f'Type {type_code}xx',
               color=colors_map[i], alpha=0.7, edgecolor='black')
        bottom_pct += percentages
    
    ax4.set_xlabel('Threshold (Record Length >=)', fontsize=12)
    ax4.set_ylabel('Percentage (%)', fontsize=12)
    ax4.set_title('Type Distribution by Threshold (Percentage)', fontsize=14, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels([f'>={t}' for t in thresholds], rotation=45, ha='right')
    ax4.legend(loc='upper right', fontsize=9)
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.set_ylim(0, 100)
    
    # 5. Files count by threshold (line chart)
    ax5 = plt.subplot(3, 2, 5)
    threshold_counts = [sum(type_by_threshold[threshold].values()) for threshold in thresholds]
    ax5.plot(thresholds, threshold_counts, marker='o', linewidth=2, markersize=8)
    ax5.set_xlabel('Threshold (Record Length >=)', fontsize=12)
    ax5.set_ylabel('Number of Files', fontsize=12)
    ax5.set_title('Files Count by Threshold', fontsize=14, fontweight='bold')
    ax5.set_xscale('log', base=2)
    ax5.grid(True, alpha=0.3)
    
    # Add value labels
    for threshold, count in zip(thresholds, threshold_counts):
        ax5.text(threshold, count, f'{count:,}', ha='center', va='bottom', fontsize=9)
    
    # 6. Type distribution by interval (heatmap-like bar chart)
    ax6 = plt.subplot(3, 2, 6)
    interval_order_plot = ["64-127", "128-255", "256-511", "512-1023", 
                          "1024-2047", "2048-4095", "4096-8191", ">=8192"]
    intervals_plot = [interval for interval in interval_order_plot if interval in type_by_interval]
    
    if intervals_plot:
        x_pos = np.arange(len(intervals_plot))
        width = 0.15
        
        for i, type_code in enumerate(type_codes):
            counts = [type_by_interval[interval][type_code] for interval in intervals_plot]
            offset = (i - len(type_codes)/2 + 0.5) * width
            ax6.bar(x_pos + offset, counts, width, label=f'Type {type_code}xx',
                   color=colors_map[i], alpha=0.7, edgecolor='black')
        
        ax6.set_xlabel('Record Length Interval', fontsize=12)
        ax6.set_ylabel('Number of Files', fontsize=12)
        ax6.set_title('Type Distribution by Record Length Interval', fontsize=14, fontweight='bold')
        ax6.set_xticks(x_pos)
        ax6.set_xticklabels(intervals_plot, rotation=45, ha='right')
        ax6.legend(loc='upper right', fontsize=9)
        ax6.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    output_file = output_path / "record_length_type_distribution.png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  Visualization saved: {output_file}")


def main():
    npz_dir = r"F:\Datasets\AIS_data\data_MMSI_match\tb_npz_normalized"
    output_dir = r"E:\AIS\task1\analysis\tb_npz_norm"
    
    print("=" * 60)
    print("NPZ Record Length and Type Distribution Analysis Tool")
    print("=" * 60)
    print(f"\nNPZ directory: {npz_dir}")
    print(f"Output directory: {output_dir}\n")
    
    analyze_npz_record_length(npz_dir, output_dir)


if __name__ == "__main__":
    main()









