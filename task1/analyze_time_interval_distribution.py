import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict

def analyze_time_interval_distribution(npz_dir, output_dir):
    """
    Analyze time interval distribution across all NPZ files
    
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
    print("Time Interval Distribution Analysis")
    print("=" * 60)
    print(f"\nFound {len(npz_files):,} NPZ files\n")
    print("Processing files...")
    print("-" * 60)
    
    # Collect all time intervals
    all_intervals = []
    file_max_intervals = []
    file_min_intervals = []
    threshold_24h = 24 * 3600  # 24 hours in seconds
    intervals_24h_plus = []
    intervals_below_24h = []
    
    error_count = 0
    
    for idx, npz_file in enumerate(npz_files, 1):
        try:
            data = np.load(npz_file, allow_pickle=True)
            
            if 'time_interval' not in data:
                continue
            
            time_intervals = data['time_interval']
            
            if len(time_intervals) == 0:
                continue
            
            # Skip first interval (always 0)
            if len(time_intervals) > 1:
                intervals = time_intervals[1:]  # Skip first 0
            else:
                intervals = time_intervals
            
            all_intervals.extend(intervals.tolist())
            
            # Track file-level statistics
            max_interval = np.max(intervals)
            min_interval = np.min(intervals)
            file_max_intervals.append(max_interval)
            file_min_intervals.append(min_interval)
            
            # Separate intervals by threshold
            intervals_24h_plus.extend(intervals[intervals >= threshold_24h].tolist())
            intervals_below_24h.extend(intervals[intervals < threshold_24h].tolist())
            
            # Progress update every 1000 files
            if idx % 1000 == 0:
                print(f"Progress: {idx:,}/{len(npz_files):,} files processed, "
                      f"total intervals: {len(all_intervals):,}")
        
        except Exception as e:
            error_count += 1
            if error_count <= 10:
                print(f"  Error reading {npz_file.name}: {e}")
            continue
    
    print("-" * 60)
    
    if not all_intervals:
        print("\nError: No valid time_interval data found")
        return
    
    all_intervals = np.array(all_intervals)
    
    # Calculate basic statistics
    overall_max = np.max(all_intervals)
    overall_min = np.min(all_intervals)
    overall_mean = np.mean(all_intervals)
    overall_median = np.median(all_intervals)
    overall_std = np.std(all_intervals)
    overall_percentiles = {
        '25th': np.percentile(all_intervals, 25),
        '50th': np.percentile(all_intervals, 50),
        '75th': np.percentile(all_intervals, 75),
        '90th': np.percentile(all_intervals, 90),
        '95th': np.percentile(all_intervals, 95),
        '99th': np.percentile(all_intervals, 99)
    }
    
    # File-level statistics
    file_max_max = np.max(file_max_intervals)
    file_max_mean = np.mean(file_max_intervals)
    file_max_median = np.median(file_max_intervals)
    
    # Generate report
    generate_report(all_intervals, intervals_below_24h, intervals_24h_plus,
                   overall_max, overall_min, overall_mean, overall_median, overall_std,
                   overall_percentiles, file_max_max, file_max_mean, file_max_median,
                   len(npz_files), len(all_intervals), error_count, output_path)
    
    # Generate visualizations
    generate_visualizations(all_intervals, intervals_below_24h, intervals_24h_plus,
                          file_max_intervals, output_path)
    
    print("\n" + "=" * 60)
    print("Analysis completed!")
    print("=" * 60)
    print(f"Output directory: {output_path}")
    print("=" * 60 + "\n")


def generate_report(all_intervals, intervals_below_24h, intervals_24h_plus,
                   overall_max, overall_min, overall_mean, overall_median, overall_std,
                   overall_percentiles, file_max_max, file_max_mean, file_max_median,
                   total_files, total_intervals, error_count, output_path):
    """
    Generate text report
    """
    report_file = output_path / "time_interval_distribution_report.txt"
    
    threshold_24h = 24 * 3600
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("Time Interval Distribution Analysis Report\n")
        f.write("=" * 60 + "\n\n")
        
        # Basic statistics
        f.write("Basic Statistics\n")
        f.write("-" * 60 + "\n")
        f.write(f"Total files processed: {total_files:,}\n")
        f.write(f"Files with errors: {error_count}\n")
        f.write(f"Total intervals: {total_intervals:,}\n")
        f.write(f"Intervals > 24 hours: {len(intervals_24h_plus):,}\n")
        f.write(f"Intervals < 24 hours: {len(intervals_below_24h):,}\n\n")
        
        # Overall statistics
        f.write("Overall Interval Statistics\n")
        f.write("-" * 60 + "\n")
        f.write(f"Maximum: {overall_max:.6f} seconds ({overall_max/3600:.2f} hours)\n")
        f.write(f"Minimum: {overall_min:.6f} seconds ({overall_min:.2f} seconds)\n")
        f.write(f"Mean: {overall_mean:.6f} seconds ({overall_mean/3600:.2f} hours)\n")
        f.write(f"Median: {overall_median:.6f} seconds ({overall_median/3600:.2f} hours)\n")
        f.write(f"Standard Deviation: {overall_std:.6f} seconds ({overall_std/3600:.2f} hours)\n\n")
        
        # Percentiles
        f.write("Percentiles\n")
        f.write("-" * 60 + "\n")
        for name, value in overall_percentiles.items():
            f.write(f"{name}: {value:.6f} seconds ({value/3600:.2f} hours)\n")
        f.write("\n")
        
        # File-level statistics
        f.write("File-Level Maximum Interval Statistics\n")
        f.write("-" * 60 + "\n")
        f.write(f"Maximum of file maximums: {file_max_max:.6f} seconds ({file_max_max/3600:.2f} hours)\n")
        f.write(f"Mean of file maximums: {file_max_mean:.6f} seconds ({file_max_mean/3600:.2f} hours)\n")
        f.write(f"Median of file maximums: {file_max_median:.6f} seconds ({file_max_median/3600:.2f} hours)\n\n")
        
        # Distribution by 1-hour intervals
        f.write("Distribution by 1-Hour Intervals\n")
        f.write("-" * 60 + "\n")
        max_hours = int(np.ceil(overall_max / 3600))
        hour_bins = list(range(0, min(max_hours + 1, 100)))  # Up to 100 hours
        hour_counts = np.histogram(all_intervals, bins=[h * 3600 for h in hour_bins])[0]
        
        for i, count in enumerate(hour_counts):
            if count > 0:
                hour_range = f"{i}-{i+1}h"
                percentage = (count / total_intervals) * 100
                f.write(f"{hour_range:10s}: {count:>12,} ({percentage:>6.2f}%)\n")
        f.write("\n")
        
        # Distribution by custom intervals
        f.write("Distribution by Custom Intervals\n")
        f.write("-" * 60 + "\n")
        custom_bins = [
            (0, 60, "0-1min"),
            (60, 300, "1-5min"),
            (300, 1800, "5-30min"),
            (1800, 3600, "30-60min"),
            (3600, 7200, "1-2h"),
            (7200, 21600, "2-6h"),
            (21600, threshold_24h, "6-24h"),
            (threshold_24h, threshold_24h * 3, "24-72h"),
            (threshold_24h * 3, np.inf, ">72h")
        ]
        
        for bin_min, bin_max, label in custom_bins:
            if bin_max == np.inf:
                count = np.sum(all_intervals >= bin_min)
            else:
                count = np.sum((all_intervals >= bin_min) & (all_intervals < bin_max))
            percentage = (count / total_intervals) * 100
            f.write(f"{label:15s}: {count:>12,} ({percentage:>6.2f}%)\n")
        f.write("\n")
        
        # Intervals > 24h statistics
        if intervals_24h_plus:
            intervals_24h_array = np.array(intervals_24h_plus)
            f.write("Intervals > 24 Hours Statistics\n")
            f.write("-" * 60 + "\n")
            f.write(f"Count: {len(intervals_24h_plus):,}\n")
            f.write(f"Maximum: {np.max(intervals_24h_array):.6f} seconds ({np.max(intervals_24h_array)/3600:.2f} hours)\n")
            f.write(f"Mean: {np.mean(intervals_24h_array):.6f} seconds ({np.mean(intervals_24h_array)/3600:.2f} hours)\n")
            f.write(f"Median: {np.median(intervals_24h_array):.6f} seconds ({np.median(intervals_24h_array)/3600:.2f} hours)\n\n")
        
        # Intervals < 24h statistics
        if intervals_below_24h:
            intervals_below_array = np.array(intervals_below_24h)
            f.write("Intervals < 24 Hours Statistics\n")
            f.write("-" * 60 + "\n")
            f.write(f"Count: {len(intervals_below_24h):,}\n")
            f.write(f"Maximum: {np.max(intervals_below_array):.6f} seconds ({np.max(intervals_below_array)/3600:.2f} hours)\n")
            f.write(f"Mean: {np.mean(intervals_below_array):.6f} seconds ({np.mean(intervals_below_array)/3600:.2f} hours)\n")
            f.write(f"Median: {np.median(intervals_below_array):.6f} seconds ({np.median(intervals_below_array)/3600:.2f} hours)\n")
    
    print(f"  Report saved: {report_file}")


def generate_visualizations(all_intervals, intervals_below_24h, intervals_24h_plus,
                           file_max_intervals, output_path):
    """
    Generate visualization charts
    """
    threshold_24h = 24 * 3600
    
    # Create figure with multiple subplots
    fig = plt.figure(figsize=(20, 16))
    
    # 1. Histogram by 1-hour intervals (up to 24 hours)
    ax1 = plt.subplot(3, 2, 1)
    max_hours_plot = 24
    hour_bins = [h * 3600 for h in range(0, max_hours_plot + 1)]
    counts, bins, patches = ax1.hist(all_intervals[all_intervals < max_hours_plot * 3600],
                                     bins=hour_bins, edgecolor='black', alpha=0.7)
    ax1.set_xlabel('Time Interval (hours)', fontsize=12)
    ax1.set_ylabel('Count', fontsize=12)
    ax1.set_title('Distribution by 1-Hour Intervals (0-24h)', fontsize=14, fontweight='bold')
    ax1.set_xticks(range(0, max_hours_plot + 1, 2))
    ax1.set_xticklabels(range(0, max_hours_plot + 1, 2))
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_yscale('log')
    
    # 2. Histogram by custom intervals (bar chart)
    ax2 = plt.subplot(3, 2, 2)
    custom_bins = [
        (0, 60, "0-1min"),
        (60, 300, "1-5min"),
        (300, 1800, "5-30min"),
        (1800, 3600, "30-60min"),
        (3600, 7200, "1-2h"),
        (7200, 21600, "2-6h"),
        (21600, threshold_24h, "6-24h"),
        (threshold_24h, threshold_24h * 3, "24-72h"),
        (threshold_24h * 3, np.inf, ">72h")
    ]
    
    labels = []
    counts_custom = []
    for bin_min, bin_max, label in custom_bins:
        labels.append(label)
        if bin_max == np.inf:
            count = np.sum(all_intervals >= bin_min)
        else:
            count = np.sum((all_intervals >= bin_min) & (all_intervals < bin_max))
        counts_custom.append(count)
    
    bars = ax2.bar(labels, counts_custom, edgecolor='black', alpha=0.7)
    ax2.set_xlabel('Time Interval Range', fontsize=12)
    ax2.set_ylabel('Count', fontsize=12)
    ax2.set_title('Distribution by Custom Intervals', fontsize=14, fontweight='bold')
    ax2.set_yscale('log')
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height):,}', ha='center', va='bottom', fontsize=8)
    
    # 3. Histogram of all intervals (log scale, up to 72 hours)
    ax3 = plt.subplot(3, 2, 3)
    max_plot = threshold_24h * 3  # 72 hours
    intervals_plot = all_intervals[all_intervals < max_plot]
    ax3.hist(intervals_plot, bins=100, edgecolor='black', alpha=0.7)
    ax3.set_xlabel('Time Interval (seconds)', fontsize=12)
    ax3.set_ylabel('Count', fontsize=12)
    ax3.set_title('Overall Distribution (0-72h, 100 bins)', fontsize=14, fontweight='bold')
    ax3.set_yscale('log')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Add vertical line at 24 hours
    ax3.axvline(x=threshold_24h, color='r', linestyle='--', linewidth=2, label='24 hours')
    ax3.legend()
    
    # 4. Box plot of intervals < 24h
    ax4 = plt.subplot(3, 2, 4)
    if intervals_below_24h:
        intervals_below_array = np.array(intervals_below_24h)
        # Sample if too many points for box plot
        if len(intervals_below_array) > 100000:
            sample_indices = np.random.choice(len(intervals_below_array), 100000, replace=False)
            intervals_sample = intervals_below_array[sample_indices]
        else:
            intervals_sample = intervals_below_array
        
        ax4.boxplot(intervals_sample / 3600, vert=True)
        ax4.set_ylabel('Time Interval (hours)', fontsize=12)
        ax4.set_title('Box Plot: Intervals < 24 Hours', fontsize=14, fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='y')
    
    # 5. Distribution of file maximum intervals
    ax5 = plt.subplot(3, 2, 5)
    file_max_array = np.array(file_max_intervals)
    ax5.hist(file_max_array / 3600, bins=50, edgecolor='black', alpha=0.7)
    ax5.set_xlabel('Maximum Interval per File (hours)', fontsize=12)
    ax5.set_ylabel('Number of Files', fontsize=12)
    ax5.set_title('Distribution of File Maximum Intervals', fontsize=14, fontweight='bold')
    ax5.set_yscale('log')
    ax5.grid(True, alpha=0.3, axis='y')
    ax5.axvline(x=24, color='r', linestyle='--', linewidth=2, label='24 hours')
    ax5.legend()
    
    # 6. Cumulative distribution
    ax6 = plt.subplot(3, 2, 6)
    sorted_intervals = np.sort(all_intervals)
    cumulative = np.arange(1, len(sorted_intervals) + 1) / len(sorted_intervals)
    ax6.plot(sorted_intervals / 3600, cumulative * 100, linewidth=2)
    ax6.set_xlabel('Time Interval (hours)', fontsize=12)
    ax6.set_ylabel('Cumulative Percentage (%)', fontsize=12)
    ax6.set_title('Cumulative Distribution Function', fontsize=14, fontweight='bold')
    ax6.grid(True, alpha=0.3)
    ax6.axvline(x=24, color='r', linestyle='--', linewidth=2, label='24 hours')
    ax6.legend()
    ax6.set_xlim(0, min(72, np.max(sorted_intervals) / 3600))
    
    plt.tight_layout()
    
    output_file = output_path / "time_interval_distribution.png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  Visualization saved: {output_file}")


def main():
    npz_dir = r"F:\Datasets\AIS_data\data_MMSI_match\tb_npz"
    output_dir = r"E:\AIS\task1\analysis\time_interval"
    
    print("=" * 60)
    print("Time Interval Distribution Analysis Tool")
    print("=" * 60)
    print(f"\nNPZ directory: {npz_dir}")
    print(f"Output directory: {output_dir}\n")
    
    analyze_time_interval_distribution(npz_dir, output_dir)


if __name__ == "__main__":
    main()










