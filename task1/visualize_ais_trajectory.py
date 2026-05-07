import csv
import os
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

# Try to import cartopy for map background
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False
    print("Warning: cartopy not installed. Map background will be limited.")
    print("Install with: pip install cartopy")

def read_coordinates_streaming(csv_file, sample_rate=1000):
    """
    Stream read longitude and latitude columns from CSV file with sampling
    
    Parameters:
        csv_file: CSV file path
        sample_rate: Sampling rate, take 1 point every sample_rate points (reduce precision)
    
    Returns:
        coordinates: numpy array, shape (N, 2), each row is [longitude, latitude]
    """
    coordinates = []
    total_rows = 0
    valid_count = 0
    invalid_count = 0
    
    print(f"Reading file: {csv_file}...")
    print(f"Sampling rate: take 1 point every {sample_rate} points (reduce precision)")
    
    try:
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            
            # Check required columns
            if 'longitude' not in reader.fieldnames:
                print("Error: 'longitude' column not found in file")
                return None
            
            if 'latitude' not in reader.fieldnames:
                print("Error: 'latitude' column not found in file")
                return None
            
            # Stream read and sample
            for row_idx, row in enumerate(reader):
                total_rows += 1
                
                # Sampling: only process 1 point every sample_rate points
                if row_idx % sample_rate != 0:
                    continue
                
                try:
                    lon_str = str(row.get('longitude', '')).strip()
                    lat_str = str(row.get('latitude', '')).strip()
                    
                    if lon_str and lat_str:
                        lon = float(lon_str)
                        lat = float(lat_str)
                        
                        # Validate coordinate range (China sea area approximate range)
                        if 70 <= lon <= 140 and 0 <= lat <= 50:
                            coordinates.append([lon, lat])
                            valid_count += 1
                        else:
                            invalid_count += 1
                    else:
                        invalid_count += 1
                except (ValueError, TypeError):
                    invalid_count += 1
                
                # Print progress every 1 million rows
                if total_rows % 1000000 == 0:
                    print(f"  Processed {total_rows:,} rows, sampled {valid_count:,} valid coordinates...")
            
            print(f"  Reading complete: Total rows {total_rows:,}, sampled {valid_count:,} valid coordinates")
            
            if valid_count == 0:
                print("  Warning: No valid coordinate data")
                return None
            
            # Convert to numpy array
            coordinates_array = np.array(coordinates, dtype=np.float32)
            print(f"  Memory usage: {coordinates_array.nbytes / 1024 / 1024:.2f} MB")
            
            return coordinates_array
    
    except Exception as e:
        print(f"Error reading file: {e}")
        import traceback
        traceback.print_exc()
        return None


def create_map_image(coordinates, output_file, dpi=150):
    """
    Create map image and visualize trajectory points with map background
    
    Parameters:
        coordinates: numpy array, shape (N, 2), each row is [longitude, latitude]
        output_file: Output PNG file path
        dpi: Image resolution (lower DPI reduces file size)
    """
    if coordinates is None or len(coordinates) == 0:
        print("Error: No coordinate data")
        return False
    
    print(f"\nCreating map visualization...")
    print(f"  Coordinate points: {len(coordinates):,}")
    
    # Calculate data range
    lons = coordinates[:, 0]
    lats = coordinates[:, 1]
    
    lon_min, lon_max = lons.min(), lons.max()
    lat_min, lat_max = lats.min(), lats.max()
    center_lon = (lon_min + lon_max) / 2
    center_lat = (lat_min + lat_max) / 2
    
    print(f"  Longitude range: {lon_min:.4f} ~ {lon_max:.4f}")
    print(f"  Latitude range: {lat_min:.4f} ~ {lat_max:.4f}")
    print(f"  Center point: ({center_lat:.4f}, {center_lon:.4f})")
    
    # Create figure
    fig = plt.figure(figsize=(16, 12), dpi=dpi)
    
    # Create map with background
    if HAS_CARTOPY:
        # Use cartopy for map background with land/sea distinction
        ax = plt.axes(projection=ccrs.PlateCarree())
        
        # Set map extent with margin
        lon_margin = (lon_max - lon_min) * 0.1
        lat_margin = (lat_max - lat_min) * 0.1
        ax.set_extent([lon_min - lon_margin, lon_max + lon_margin,
                      lat_min - lat_margin, lat_max + lat_margin],
                     crs=ccrs.PlateCarree())
        
        # Set background color to white (for ocean and rivers)
        # Use set_facecolor for GeoAxes
        ax.set_facecolor('white')
        
        # Add map features
        # Land: light gray
        ax.add_feature(cfeature.LAND, facecolor='#E0E0E0', edgecolor='none', zorder=1)
        
        # Coastline: thin black line to separate land and sea
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor='black', zorder=2)
        
        # Ocean and rivers: white (default background, no need to add)
        # Note: We don't add OCEAN feature to keep it white
        
        # Add gridlines
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                         linewidth=0.5, color='gray', alpha=0.5, linestyle='--', zorder=3)
        gl.top_labels = False
        gl.right_labels = False
        
        print(f"  Using cartopy map background (land: light gray, sea: white)")
    else:
        # Fallback: simple plot without map background
        ax = fig.add_subplot(111)
        lon_margin = (lon_max - lon_min) * 0.1
        lat_margin = (lat_max - lat_min) * 0.1
        ax.set_xlim(lon_min - lon_margin, lon_max + lon_margin)
        ax.set_ylim(lat_min - lat_margin, lat_max + lat_margin)
        ax.set_facecolor('white')  # White background
        ax.grid(True, alpha=0.3, linestyle='--')
        print(f"  Warning: cartopy not available, using simple plot without map background")
    
    # Plot trajectory points
    print(f"  Plotting trajectory points...")
    
    # Adjust point size and transparency based on point count
    if len(coordinates) > 100000:
        # Large number of points: use very small points with low transparency
        alpha = 0.1
        s = 0.5
    elif len(coordinates) > 10000:
        # Medium number: moderate points and transparency
        alpha = 0.3
        s = 1.0
    else:
        # Small number: normal size
        alpha = 0.5
        s = 2.0
    
    # Plot scatter points (on top of map features)
    if HAS_CARTOPY:
        scatter = ax.scatter(lons, lats, c='red', s=s, alpha=alpha, 
                           edgecolors='none', marker='.', 
                           transform=ccrs.PlateCarree(), zorder=10)
    else:
        scatter = ax.scatter(lons, lats, c='red', s=s, alpha=alpha, 
                           edgecolors='none', marker='.', zorder=10)
    
    # Add labels and title (all in English)
    if not HAS_CARTOPY:
        ax.set_xlabel('Longitude', fontsize=12)
        ax.set_ylabel('Latitude', fontsize=12)
    
    ax.set_title(f'AIS Trajectory Visualization\nPoints: {len(coordinates):,} (sampled)', 
                fontsize=14, fontweight='bold')
    
    # Add statistics text box (all in English)
    stats_text = f"""Statistics:
Total Points: {len(coordinates):,}
Lon Range: {lon_min:.4f} ~ {lon_max:.4f}
Lat Range: {lat_min:.4f} ~ {lat_max:.4f}
Center: ({center_lat:.4f}, {center_lon:.4f})"""
    
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    # Save image
    print(f"  Saving image to: {output_file}")
    print(f"  Image size: {fig.get_size_inches()[0]*dpi:.0f} x {fig.get_size_inches()[1]*dpi:.0f} pixels")
    print(f"  DPI: {dpi} (lower DPI reduces file size)")
    
    plt.savefig(output_file, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close()  # Close figure to release memory
    
    # Get file size
    file_size = os.path.getsize(output_file) / 1024 / 1024
    print(f"  Success! File size: {file_size:.2f} MB")
    
    return True


def visualize_ais_trajectory(csv_file, sample_rate=1000, dpi=150):
    """
    Visualize AIS trajectory
    
    Parameters:
        csv_file: CSV file path
        sample_rate: Sampling rate, take 1 point every sample_rate points (default 1000)
        dpi: Image resolution (default 150, lower reduces file size)
    """
    csv_path = Path(csv_file)
    
    if not csv_path.exists():
        print(f"Error: File not found: {csv_file}")
        return False
    
    # Read coordinates (streaming read with sampling)
    coordinates = read_coordinates_streaming(csv_file, sample_rate=sample_rate)
    
    if coordinates is None:
        return False
    
    # Create output folder
    output_dir = csv_path.parent / "Map_Visualization"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {output_dir}")
    
    # Generate output filename (same name as CSV file, extension .png)
    output_file = output_dir / f"{csv_path.stem}.png"
    
    # Create map
    success = create_map_image(coordinates, output_file, dpi=dpi)
    
    # Clean up memory
    del coordinates
    
    if success:
        print(f"\n{'='*60}")
        print("Visualization complete!")
        print(f"{'='*60}")
        print(f"Image file: {output_file}")
        print(f"{'='*60}\n")
        return True
    else:
        return False


def main():
    print("="*60)
    print("AIS Trajectory Visualization Tool")
    print("Read longitude and latitude from CSV, generate PNG map visualization")
    print("="*60)
    
    # Get CSV file path
    if len(sys.argv) > 1:
        # From command line argument
        csv_file = sys.argv[1].strip().strip('"').strip("'")
    else:
        # Interactive input
        csv_file = input("\nEnter CSV file path: ").strip().strip('"').strip("'")
    
    # Check path
    if not csv_file:
        print("Error: CSV file path not provided")
        return
    
    # Ask for sampling rate and DPI (optional)
    print("\nTip: For large files (>10M points), use sampling to reduce precision and file size")
    sample_input = input("Sampling rate (take 1 point every N points, default 1000, press Enter for default): ").strip()
    sample_rate = int(sample_input) if sample_input else 1000
    
    dpi_input = input("Image DPI (default 150, lower reduces file size, press Enter for default): ").strip()
    dpi = int(dpi_input) if dpi_input else 150
    
    # Execute visualization
    visualize_ais_trajectory(csv_file, sample_rate=sample_rate, dpi=dpi)


if __name__ == "__main__":
    main()
