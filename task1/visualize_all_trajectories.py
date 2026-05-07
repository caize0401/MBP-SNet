import csv
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

# Try to import cartopy for map background
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False
    print("Warning: cartopy not installed. Map background will be limited.")
    print("Install with: pip install cartopy")

def read_merged_ship_types(csv_file):
    """
    Read merged ship types CSV file
    
    Parameters:
        csv_file: Path to CSV file
    
    Returns:
        ship_dict: Dictionary mapping MMSI -> ship type code
    """
    ship_dict = {}
    
    if not csv_file.exists():
        print(f"Error: File not found: {csv_file}")
        return ship_dict
    
    try:
        with open(csv_file, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            for row in reader:
                mmsi = str(row.get('SHIP_MMSI', '')).strip()
                code = str(row.get('SHIP_TYPE_CODE', '')).strip()
                if mmsi and code:
                    # Normalize code (ensure 3 digits, remove leading zeros)
                    code = code.lstrip('0')
                    if not code:
                        code = '0'
                    # Ensure 3 digits
                    if len(code) < 3:
                        code = code.zfill(3)
                    elif len(code) > 3:
                        # Take first 3 digits if longer
                        code = code[:3]
                    ship_dict[mmsi] = code
    except Exception as e:
        print(f"Error reading file {csv_file}: {e}")
        import traceback
        traceback.print_exc()
        return ship_dict
    
    return ship_dict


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


def get_category_colors():
    """
    Get color mapping for 7 categories
    
    Returns:
        category_colors: Dictionary mapping category -> color
    """
    # 7 categories with distinct colors
    colors = {
        '0': '#FF0000',  # Red
        '1': '#00FF00',  # Green
        '2': '#0000FF',  # Blue
        '3': '#FFFF00',  # Yellow
        '4': '#FF00FF',  # Magenta
        '5': '#00FFFF',  # Cyan
        '6': '#FFA500',  # Orange
        '7': '#800080',  # Purple
        '8': '#FFC0CB',  # Pink
        '9': '#A52A2A',  # Brown
    }
    return colors


def read_trajectory_points(csv_file):
    """
    Read all trajectory points from a CSV file
    
    Parameters:
        csv_file: CSV file path
    
    Returns:
        coordinates: List of [longitude, latitude] tuples
    """
    coordinates = []
    
    try:
        with open(csv_file, 'r', encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f)
            
            # Check required columns
            if 'longitude' not in reader.fieldnames or 'latitude' not in reader.fieldnames:
                return coordinates
            
            for row in reader:
                try:
                    lon_str = str(row.get('longitude', '')).strip()
                    lat_str = str(row.get('latitude', '')).strip()
                    
                    if lon_str and lat_str:
                        lon = float(lon_str)
                        lat = float(lat_str)
                        
                        # Validate coordinate range
                        if 70 <= lon <= 140 and 0 <= lat <= 50:
                            coordinates.append([lon, lat])
                except (ValueError, TypeError):
                    continue
    except Exception as e:
        print(f"  Warning: Error reading {csv_file.name}: {e}")
    
    return coordinates


def collect_all_trajectories(base_path, ship_types_dict):
    """
    Collect all trajectory data from subfolders
    
    Parameters:
        base_path: Base directory path
        ship_types_dict: Dictionary mapping MMSI -> ship type code
    
    Returns:
        points_by_category: Dictionary mapping category -> list of [lon, lat] tuples
        trajectories_by_ship: Dictionary mapping (folder_name, mmsi) -> list of [lon, lat] tuples
    """
    base = Path(base_path)
    
    # Get all subfolders
    subfolders = sorted([f for f in base.iterdir() if f.is_dir()])
    
    print(f"Found {len(subfolders)} subfolders\n")
    
    points_by_category = defaultdict(list)
    trajectories_by_ship = {}
    category_colors = get_category_colors()
    
    total_files = 0
    total_points = 0
    
    for folder in subfolders:
        folder_name = folder.name
        print(f"Processing folder: {folder_name}...")
        
        # Find all CSV files (excluding ship type CSV files)
        csv_files = [f for f in folder.glob("*.csv") 
                    if "船舶类型" not in f.name and "汇总" not in f.name]
        
        print(f"  Found {len(csv_files)} CSV files")
        
        folder_points = 0
        
        for csv_file in csv_files:
            # Extract MMSI from filename (assuming format: MMSI.csv)
            mmsi = csv_file.stem.strip()
            
            if not mmsi:
                continue
            
            # Get ship type and category
            ship_type = ship_types_dict.get(mmsi, '000')
            category = get_category(ship_type)
            
            # Read trajectory points
            coordinates = read_trajectory_points(csv_file)
            
            if coordinates:
                # Add to category points
                points_by_category[category].extend(coordinates)
                
                # Store trajectory for this ship (treat same ship in different folders as separate)
                ship_key = (folder_name, mmsi)
                trajectories_by_ship[ship_key] = coordinates
                
                folder_points += len(coordinates)
                total_points += len(coordinates)
            
            total_files += 1
            
            # Progress update every 1000 files
            if total_files % 1000 == 0:
                print(f"    Processed {total_files:,} files, {total_points:,} points...")
        
        print(f"  Completed: {folder_points:,} points from {len(csv_files)} files\n")
    
    print(f"Total: {total_files:,} files, {total_points:,} points")
    print(f"Categories found: {sorted(points_by_category.keys())}\n")
    
    return points_by_category, trajectories_by_ship


def create_map_with_points(points_by_category, output_file, dpi=150):
    """
    Create map visualization with trajectory points only
    
    Parameters:
        points_by_category: Dictionary mapping category -> list of [lon, lat] tuples
        output_file: Output PNG file path
        dpi: Image resolution
    """
    # Calculate overall data range
    all_lons = []
    all_lats = []
    for points in points_by_category.values():
        for lon, lat in points:
            all_lons.append(lon)
            all_lats.append(lat)
    
    if not all_lons:
        print("Error: No coordinate data")
        return False
    
    all_lons = np.array(all_lons)
    all_lats = np.array(all_lats)
    
    lon_min, lon_max = all_lons.min(), all_lons.max()
    lat_min, lat_max = all_lats.min(), all_lats.max()
    center_lon = (lon_min + lon_max) / 2
    center_lat = (lat_min + lat_max) / 2
    
    print(f"Creating points-only visualization...")
    print(f"  Total points: {len(all_lons):,}")
    print(f"  Longitude range: {lon_min:.4f} ~ {lon_max:.4f}")
    print(f"  Latitude range: {lat_min:.4f} ~ {lat_max:.4f}")
    
    # Create figure
    fig = plt.figure(figsize=(20, 16), dpi=dpi)
    
    # Create map with background
    if HAS_CARTOPY:
        ax = plt.axes(projection=ccrs.PlateCarree())
        
        lon_margin = (lon_max - lon_min) * 0.1
        lat_margin = (lat_max - lat_min) * 0.1
        ax.set_extent([lon_min - lon_margin, lon_max + lon_margin,
                      lat_min - lat_margin, lat_max + lat_margin],
                     crs=ccrs.PlateCarree())
        
        ax.set_facecolor('white')
        ax.add_feature(cfeature.LAND, facecolor='#E0E0E0', edgecolor='none', zorder=1)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor='black', zorder=2)
        
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                         linewidth=0.5, color='gray', alpha=0.5, linestyle='--', zorder=3)
        gl.top_labels = False
        gl.right_labels = False
    else:
        ax = fig.add_subplot(111)
        lon_margin = (lon_max - lon_min) * 0.1
        lat_margin = (lat_max - lat_min) * 0.1
        ax.set_xlim(lon_min - lon_margin, lon_max + lon_margin)
        ax.set_ylim(lat_min - lat_margin, lat_max + lat_margin)
        ax.set_facecolor('white')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xlabel('Longitude', fontsize=12)
        ax.set_ylabel('Latitude', fontsize=12)
    
    # Plot points by category with different colors
    category_colors = get_category_colors()
    legend_elements = []
    
    print(f"  Plotting points by category...")
    for category in sorted(points_by_category.keys()):
        points = points_by_category[category]
        if not points:
            continue
        
        points_array = np.array(points)
        color = category_colors.get(category, '#000000')
        
        # Use very small points with low alpha for large datasets
        alpha = 0.3 if len(points) > 100000 else 0.5
        s = 0.3 if len(points) > 100000 else 0.5
        
        if HAS_CARTOPY:
            ax.scatter(points_array[:, 0], points_array[:, 1], 
                      c=color, s=s, alpha=alpha, edgecolors='none', marker='.',
                      transform=ccrs.PlateCarree(), zorder=10, label=f'Category {category}xx')
        else:
            ax.scatter(points_array[:, 0], points_array[:, 1], 
                      c=color, s=s, alpha=alpha, edgecolors='none', marker='.',
                      zorder=10, label=f'Category {category}xx')
        
        legend_elements.append(f'Category {category}xx: {len(points):,} points')
    
    # Add legend
    ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
    
    # Add title
    total_points = sum(len(points) for points in points_by_category.values())
    ax.set_title(f'AIS Trajectory Points Visualization\nTotal Points: {total_points:,}', 
                fontsize=16, fontweight='bold')
    
    # Add statistics
    stats_text = f"""Statistics:
Total Points: {total_points:,}
Lon Range: {lon_min:.4f} ~ {lon_max:.4f}
Lat Range: {lat_min:.4f} ~ {lat_max:.4f}
Categories: {len(points_by_category)}"""
    
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    print(f"  Saving image to: {output_file}")
    plt.savefig(output_file, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close()
    
    file_size = os.path.getsize(output_file) / 1024 / 1024
    print(f"  Success! File size: {file_size:.2f} MB\n")
    
    return True


def create_map_with_lines(trajectories_by_ship, ship_types_dict, output_file, dpi=150):
    """
    Create map visualization with trajectory lines
    
    Parameters:
        trajectories_by_ship: Dictionary mapping (folder_name, mmsi) -> list of [lon, lat] tuples
        ship_types_dict: Dictionary mapping MMSI -> ship type code
        output_file: Output PNG file path
        dpi: Image resolution
    """
    # Calculate overall data range
    all_lons = []
    all_lats = []
    for trajectory in trajectories_by_ship.values():
        for lon, lat in trajectory:
            all_lons.append(lon)
            all_lats.append(lat)
    
    if not all_lons:
        print("Error: No coordinate data")
        return False
    
    all_lons = np.array(all_lons)
    all_lats = np.array(all_lats)
    
    lon_min, lon_max = all_lons.min(), all_lons.max()
    lat_min, lat_max = all_lats.min(), all_lats.max()
    
    print(f"Creating lines visualization...")
    print(f"  Total ships: {len(trajectories_by_ship):,}")
    print(f"  Total points: {len(all_lons):,}")
    
    # Group trajectories by category
    trajectories_by_category = defaultdict(list)
    for (folder_name, mmsi), trajectory in trajectories_by_ship.items():
        ship_type = ship_types_dict.get(mmsi, '000')
        category = get_category(ship_type)
        trajectories_by_category[category].append(trajectory)
    
    # Create figure
    fig = plt.figure(figsize=(20, 16), dpi=dpi)
    
    # Create map with background
    if HAS_CARTOPY:
        ax = plt.axes(projection=ccrs.PlateCarree())
        
        lon_margin = (lon_max - lon_min) * 0.1
        lat_margin = (lat_max - lat_min) * 0.1
        ax.set_extent([lon_min - lon_margin, lon_max + lon_margin,
                      lat_min - lat_margin, lat_max + lat_margin],
                     crs=ccrs.PlateCarree())
        
        ax.set_facecolor('white')
        ax.add_feature(cfeature.LAND, facecolor='#E0E0E0', edgecolor='none', zorder=1)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor='black', zorder=2)
        
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                         linewidth=0.5, color='gray', alpha=0.5, linestyle='--', zorder=3)
        gl.top_labels = False
        gl.right_labels = False
    else:
        ax = fig.add_subplot(111)
        lon_margin = (lon_max - lon_min) * 0.1
        lat_margin = (lat_max - lat_min) * 0.1
        ax.set_xlim(lon_min - lon_margin, lon_max + lon_margin)
        ax.set_ylim(lat_min - lat_margin, lat_max + lat_margin)
        ax.set_facecolor('white')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xlabel('Longitude', fontsize=12)
        ax.set_ylabel('Latitude', fontsize=12)
    
    # Plot trajectories by category
    category_colors = get_category_colors()
    category_counts = {}
    
    print(f"  Plotting trajectories by category...")
    for category in sorted(trajectories_by_category.keys()):
        trajectories = trajectories_by_category[category]
        color = category_colors.get(category, '#000000')
        category_counts[category] = len(trajectories)
        
        # Plot each trajectory as a line
        for trajectory in trajectories:
            if len(trajectory) < 2:
                continue
            
            traj_array = np.array(trajectory)
            
            # Use low alpha for lines
            alpha = 0.2 if len(trajectories) > 1000 else 0.4
            linewidth = 0.3 if len(trajectories) > 1000 else 0.5
            
            if HAS_CARTOPY:
                ax.plot(traj_array[:, 0], traj_array[:, 1], 
                       color=color, alpha=alpha, linewidth=linewidth,
                       transform=ccrs.PlateCarree(), zorder=10)
            else:
                ax.plot(traj_array[:, 0], traj_array[:, 1], 
                       color=color, alpha=alpha, linewidth=linewidth, zorder=10)
    
    # Create legend
    legend_labels = [f'Category {cat}xx: {count:,} ships' 
                     for cat, count in sorted(category_counts.items())]
    ax.legend(legend_labels, loc='upper left', fontsize=10, framealpha=0.9)
    
    # Add title
    total_ships = len(trajectories_by_ship)
    ax.set_title(f'AIS Trajectory Lines Visualization\nTotal Ships: {total_ships:,}', 
                fontsize=16, fontweight='bold')
    
    # Add statistics
    stats_text = f"""Statistics:
Total Ships: {total_ships:,}
Total Points: {len(all_lons):,}
Lon Range: {lon_min:.4f} ~ {lon_max:.4f}
Lat Range: {lat_min:.4f} ~ {lat_max:.4f}
Categories: {len(trajectories_by_category)}"""
    
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    print(f"  Saving image to: {output_file}")
    plt.savefig(output_file, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close()
    
    file_size = os.path.getsize(output_file) / 1024 / 1024
    print(f"  Success! File size: {file_size:.2f} MB\n")
    
    return True


def main():
    base_path = Path(r"F:\Datasets\AIS_data\data_MMSI_match")
    merged_ship_types_file = base_path / "汇总船舶类型.csv"
    output_dir = base_path / "Map_Visualization"
    
    print("="*60)
    print("AIS Trajectory Visualization Tool (All Ships)")
    print("="*60)
    print(f"\nBase path: {base_path}")
    print(f"Ship types file: {merged_ship_types_file}")
    print(f"Output directory: {output_dir}\n")
    
    # Read merged ship types
    print("Reading merged ship types...")
    ship_types_dict = read_merged_ship_types(merged_ship_types_file)
    print(f"  Loaded {len(ship_types_dict):,} ships\n")
    
    # Collect all trajectories
    print("Collecting trajectories from all subfolders...")
    points_by_category, trajectories_by_ship = collect_all_trajectories(base_path, ship_types_dict)
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create visualization 1: Points only
    print("="*60)
    points_output = output_dir / "trajectory_points.png"
    create_map_with_points(points_by_category, points_output, dpi=150)
    
    # Create visualization 2: Lines
    print("="*60)
    lines_output = output_dir / "trajectory_lines.png"
    create_map_with_lines(trajectories_by_ship, ship_types_dict, lines_output, dpi=150)
    
    print("="*60)
    print("Visualization completed!")
    print("="*60)
    print(f"Output files:")
    print(f"  1. Points only: {points_output}")
    print(f"  2. Lines: {lines_output}")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()











