"""
Mozambique (Sofala) Flood Dataset Preparation Script
Prepares clean, ML-ready Sentinel-1 SAR flood dataset from SEN12FLOOD
"""

import json
import numpy as np
import rasterio
from pathlib import Path
from collections import defaultdict
from datetime import datetime

# Configuration
BASE_DIR = Path(r"C:\Users\PC\Documents\Zain_data\mozambiqu flood predictor\SEN12FLOOD")
OUTPUT_DIR = Path(r"C:\Users\PC\Documents\Zain_data\mozambiqu flood predictor\dataset")
JSON_FILE = BASE_DIR / "S1list.json"

# Mozambique (Sofala) coordinate ranges
LAT_MIN, LAT_MAX = -20.5, -18.5
LON_MIN, LON_MAX = 31.5, 36.5

# Quality threshold
VALID_PIXEL_THRESHOLD = 0.60  # 60% valid pixels required


def calculate_centroid(polygon_coords):
    """Calculate centroid of a polygon from GeoJSON coordinates."""
    coords = polygon_coords[0]  # First ring of polygon
    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    return sum(lons) / len(lons), sum(lats) / len(lats)


def is_mozambique_sofala(geo_data):
    """Check if coordinates fall within Mozambique (Sofala) region."""
    if geo_data.get('type') != 'Polygon':
        return False
    
    lon, lat = calculate_centroid(geo_data['coordinates'])
    return (LAT_MIN <= lat <= LAT_MAX) and (LON_MIN <= lon <= LON_MAX)


def load_and_validate_pair(vv_path, vh_path):
    """
    Load VV and VH images and validate spatial alignment.
    Returns: (vv_array, vh_array, valid) or (None, None, False)
    """
    try:
        with rasterio.open(vv_path) as vv_src, rasterio.open(vh_path) as vh_src:
            # Check spatial dimensions
            if vv_src.shape != vh_src.shape:
                return None, None, False
            
            # Read arrays
            vv_array = vv_src.read(1)
            vh_array = vh_src.read(1)
            
            return vv_array, vh_array, True
    except Exception as e:
        print(f"Error loading {vv_path.name}: {e}")
        return None, None, False


def calculate_valid_pixels(vv_array, vh_array):
    """
    Calculate percentage of valid (non-NoData) pixels.
    NoData = pixels that are exactly zero in BOTH VV and VH.
    """
    # Valid pixels: at least one channel is non-zero
    valid_mask = (vv_array != 0) | (vh_array != 0)
    valid_percentage = np.sum(valid_mask) / valid_mask.size
    return valid_percentage, valid_mask


def combine_channels(vv_array, vh_array):
    """Stack VV and VH as 2-channel array."""
    return np.stack([vv_array, vh_array], axis=-1)


def save_sample(combined_array, output_path):
    """Save combined VV+VH array as compressed NPZ file."""
    np.savez_compressed(output_path, combined=combined_array)


def main():
    print("=" * 80)
    print("MOZAMBIQUE (SOFALA) FLOOD DATASET PREPARATION")
    print("=" * 80)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Create output directories
    OUTPUT_DIR.mkdir(exist_ok=True)
    flooded_dir = OUTPUT_DIR / "flooded"
    non_flooded_dir = OUTPUT_DIR / "non_flooded"
    flooded_dir.mkdir(exist_ok=True)
    non_flooded_dir.mkdir(exist_ok=True)
    
    # Statistics tracking
    stats = {
        'total_sequences': 0,
        'mozambique_sequences': 0,
        'total_images_processed': 0,
        'flooded_kept': 0,
        'non_flooded_kept': 0,
        'discarded_vv_vh_mismatch': 0,
        'discarded_low_quality': 0,
        'discarded_file_not_found': 0,
    }
    
    # Detailed discard log
    discard_log = []
    
    # Load JSON metadata
    print(f"Loading metadata from: {JSON_FILE}")
    with open(JSON_FILE, 'r') as f:
        metadata = json.load(f)
    
    stats['total_sequences'] = len(metadata)
    print(f"Total sequences in dataset: {stats['total_sequences']}\n")
    
    # Filter for Mozambique sequences
    print("Filtering for Mozambique (Sofala) sequences...")
    mozambique_sequences = {}
    for seq_id, seq_data in metadata.items():
        if 'geo' in seq_data and is_mozambique_sofala(seq_data['geo']):
            mozambique_sequences[seq_id] = seq_data
            stats['mozambique_sequences'] += 1
    
    print(f"Found {stats['mozambique_sequences']} Mozambique sequences\n")
    
    if stats['mozambique_sequences'] == 0:
        print("WARNING: No Mozambique sequences found! Check coordinate ranges.")
        return
    
    # Process each Mozambique sequence
    print("Processing sequences...")
    print("-" * 80)
    
    for seq_id, seq_data in mozambique_sequences.items():
        folder = seq_data['folder']
        seq_dir = BASE_DIR / folder
        
        print(f"\nSequence {seq_id} (folder: {folder})")
        print(f"  Image count: {seq_data['count']}")
        
        # Process each image in the sequence
        for img_idx in range(1, seq_data['count'] + 1):
            img_key = str(img_idx)
            if img_key not in seq_data:
                continue
            
            img_info = seq_data[img_key]
            flooding = img_info['FLOODING']
            filename_base = img_info['filename']
            
            # Construct VV and VH file paths
            vv_pattern = f"{filename_base}_corrected_VV.tif"
            vh_pattern = f"{filename_base}_corrected_VH.tif"
            
            vv_files = list(seq_dir.glob(vv_pattern))
            vh_files = list(seq_dir.glob(vh_pattern))
            
            # Check if files exist
            if not vv_files or not vh_files:
                stats['discarded_file_not_found'] += 1
                discard_log.append({
                    'sequence': seq_id,
                    'folder': folder,
                    'image_index': img_idx,
                    'filename': filename_base,
                    'flooding': flooding,
                    'reason': 'File not found',
                    'details': f"VV found: {len(vv_files)}, VH found: {len(vh_files)}"
                })
                continue
            
            vv_path = vv_files[0]
            vh_path = vh_files[0]
            
            # Load and validate VV/VH pair
            vv_array, vh_array, valid = load_and_validate_pair(vv_path, vh_path)
            
            if not valid:
                stats['discarded_vv_vh_mismatch'] += 1
                discard_log.append({
                    'sequence': seq_id,
                    'folder': folder,
                    'image_index': img_idx,
                    'filename': filename_base,
                    'flooding': flooding,
                    'reason': 'VV/VH spatial mismatch or load error',
                    'details': f"VV: {vv_path.name}, VH: {vh_path.name}"
                })
                continue
            
            # Calculate valid pixel percentage
            valid_pct, valid_mask = calculate_valid_pixels(vv_array, vh_array)
            
            if valid_pct < VALID_PIXEL_THRESHOLD:
                stats['discarded_low_quality'] += 1
                discard_log.append({
                    'sequence': seq_id,
                    'folder': folder,
                    'image_index': img_idx,
                    'filename': filename_base,
                    'flooding': flooding,
                    'reason': f'Low quality (valid pixels: {valid_pct:.1%})',
                    'details': f"Threshold: {VALID_PIXEL_THRESHOLD:.1%}, Shape: {vv_array.shape}"
                })
                continue
            
            # Combine VV and VH channels
            combined = combine_channels(vv_array, vh_array)
            
            # Save to appropriate folder
            output_filename = f"seq{seq_id}_img{img_idx:03d}.npz"
            if flooding:
                output_path = flooded_dir / output_filename
                stats['flooded_kept'] += 1
            else:
                output_path = non_flooded_dir / output_filename
                stats['non_flooded_kept'] += 1
            
            save_sample(combined, output_path)
            stats['total_images_processed'] += 1
            
            print(f"  ✓ Image {img_idx}: {filename_base[:30]}... "
                  f"[{'FLOODED' if flooding else 'NON-FLOODED'}] "
                  f"Valid: {valid_pct:.1%}")
    
    # Generate report
    print("\n" + "=" * 80)
    print("PROCESSING COMPLETE")
    print("=" * 80)
    
    report_path = OUTPUT_DIR / "dataset_report.txt"
    with open(report_path, 'w') as f:
        f.write("MOZAMBIQUE (SOFALA) FLOOD DATASET PREPARATION REPORT\n")
        f.write("=" * 80 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("SUMMARY STATISTICS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Total sequences in dataset:        {stats['total_sequences']}\n")
        f.write(f"Mozambique (Sofala) sequences:     {stats['mozambique_sequences']}\n")
        f.write(f"Total images processed:            {stats['total_images_processed']}\n\n")
        
        f.write("SAMPLES KEPT\n")
        f.write("-" * 80 + "\n")
        f.write(f"Flooded samples:                   {stats['flooded_kept']}\n")
        f.write(f"Non-flooded samples:               {stats['non_flooded_kept']}\n")
        f.write(f"Total samples kept:                {stats['flooded_kept'] + stats['non_flooded_kept']}\n\n")
        
        f.write("SAMPLES DISCARDED\n")
        f.write("-" * 80 + "\n")
        f.write(f"File not found:                    {stats['discarded_file_not_found']}\n")
        f.write(f"VV/VH mismatch or load error:      {stats['discarded_vv_vh_mismatch']}\n")
        f.write(f"Low quality (<{VALID_PIXEL_THRESHOLD:.0%} valid pixels): {stats['discarded_low_quality']}\n")
        total_discarded = (stats['discarded_file_not_found'] + 
                          stats['discarded_vv_vh_mismatch'] + 
                          stats['discarded_low_quality'])
        f.write(f"Total samples discarded:           {total_discarded}\n\n")
        
        f.write("QUALITY PARAMETERS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Valid pixel threshold:             {VALID_PIXEL_THRESHOLD:.0%}\n")
        f.write(f"NoData definition:                 Pixels with value=0 in BOTH VV and VH\n")
        f.write(f"Geographic filter:                 Lat: [{LAT_MIN}, {LAT_MAX}], Lon: [{LON_MIN}, {LON_MAX}]\n\n")
        
        # Detailed discard log
        if discard_log:
            f.write("\nDETAILED DISCARD LOG\n")
            f.write("=" * 80 + "\n")
            f.write(f"Total discarded images: {len(discard_log)}\n\n")
            
            for i, entry in enumerate(discard_log, 1):
                f.write(f"{i}. Sequence: {entry['sequence']} | Folder: {entry['folder']} | "
                       f"Image: {entry['image_index']} | Flooding: {entry['flooding']}\n")
                f.write(f"   Filename: {entry['filename']}\n")
                f.write(f"   Reason: {entry['reason']}\n")
                f.write(f"   Details: {entry['details']}\n\n")
    
    print(f"\nReport saved to: {report_path}")
    print(f"\nDataset saved to: {OUTPUT_DIR}")
    print(f"  - Flooded samples:     {stats['flooded_kept']}")
    print(f"  - Non-flooded samples: {stats['non_flooded_kept']}")
    print(f"  - Total kept:          {stats['flooded_kept'] + stats['non_flooded_kept']}")
    print(f"  - Total discarded:     {total_discarded}")


if __name__ == "__main__":
    main()
