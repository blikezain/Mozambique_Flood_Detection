"""
NPZ Image Visualizer - Extract and display SAR images from NPZ files
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

def visualize_npz(npz_path, save_output=False, output_dir="visualizations"):
    """
    Load and visualize SAR data from NPZ file
    
    Args:
        npz_path: Path to the NPZ file
        save_output: Whether to save the visualization as PNG
        output_dir: Directory to save visualizations
    """
    # Load data
    data = np.load(npz_path)
    combined = data['combined']
    
    # Extract channels
    vv = combined[:, :, 0]
    vh = combined[:, :, 1]
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'SAR Image Visualization: {Path(npz_path).name}', fontsize=16, fontweight='bold')
    
    # VV Polarization
    im1 = axes[0, 0].imshow(vv, cmap='gray', interpolation='nearest')
    axes[0, 0].set_title('VV Polarization (Vertical-Vertical)', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Width (pixels)')
    axes[0, 0].set_ylabel('Height (pixels)')
    plt.colorbar(im1, ax=axes[0, 0], label='Backscatter Intensity')
    
    # VH Polarization
    im2 = axes[0, 1].imshow(vh, cmap='gray', interpolation='nearest')
    axes[0, 1].set_title('VH Polarization (Vertical-Horizontal)', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Width (pixels)')
    axes[0, 1].set_ylabel('Height (pixels)')
    plt.colorbar(im2, ax=axes[0, 1], label='Backscatter Intensity')
    
    # RGB Composite (False Color)
    # Normalize for better visualization
    vv_norm = (vv - vv.min()) / (vv.max() - vv.min() + 1e-8)
    vh_norm = (vh - vh.min()) / (vh.max() - vh.min() + 1e-8)
    
    # Create RGB composite: R=VV, G=VH, B=VV/VH ratio
    ratio = np.divide(vv, vh, out=np.zeros_like(vv), where=vh!=0)
    ratio_norm = (ratio - ratio.min()) / (ratio.max() - ratio.min() + 1e-8)
    
    rgb = np.stack([vv_norm, vh_norm, ratio_norm], axis=-1)
    axes[1, 0].imshow(rgb)
    axes[1, 0].set_title('RGB Composite (R=VV, G=VH, B=VV/VH)', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Width (pixels)')
    axes[1, 0].set_ylabel('Height (pixels)')
    
    # Statistics panel
    axes[1, 1].axis('off')
    stats_text = f"""
    FILE INFORMATION
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    Filename: {Path(npz_path).name}
    Shape: {combined.shape} (H×W×C)
    Data Type: {combined.dtype}
    File Size: {combined.nbytes / 1024 / 1024:.2f} MB
    
    VV CHANNEL STATISTICS
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    Min:  {vv.min():.6f}
    Max:  {vv.max():.6f}
    Mean: {vv.mean():.6f}
    Std:  {vv.std():.6f}
    Non-zero: {np.count_nonzero(vv)/vv.size*100:.1f}%
    
    VH CHANNEL STATISTICS
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    Min:  {vh.min():.6f}
    Max:  {vh.max():.6f}
    Mean: {vh.mean():.6f}
    Std:  {vh.std():.6f}
    Non-zero: {np.count_nonzero(vh)/vh.size*100:.1f}%
    
    QUALITY METRICS
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    Valid Pixels: {np.sum((vv != 0) | (vh != 0))/vv.size*100:.1f}%
    NoData Pixels: {np.sum((vv == 0) & (vh == 0))/vv.size*100:.1f}%
    """
    
    axes[1, 1].text(0.05, 0.95, stats_text, transform=axes[1, 1].transAxes,
                    fontsize=10, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    
    # Save if requested
    if save_output:
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{Path(npz_path).stem}.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved visualization to: {output_path}")
    
    plt.show()
    
    return vv, vh


def visualize_multiple(npz_files, save_output=False):
    """
    Visualize multiple NPZ files in a grid
    
    Args:
        npz_files: List of NPZ file paths
        save_output: Whether to save individual visualizations
    """
    print("=" * 80)
    print("NPZ IMAGE VISUALIZER")
    print("=" * 80)
    
    for i, npz_path in enumerate(npz_files, 1):
        print(f"\n[{i}/{len(npz_files)}] Processing: {Path(npz_path).name}")
        try:
            visualize_npz(npz_path, save_output=save_output)
        except Exception as e:
            print(f"✗ Error processing {npz_path}: {e}")
    
    print("\n" + "=" * 80)
    print("Visualization complete!")
    print("=" * 80)


if __name__ == "__main__":
    # Example usage - modify these paths as needed
    
    # Single file visualization
    sample_file = r"C:\Users\PC\Documents\Zain_data\mozambiqu flood predictor\dataset\flooded\seq0_img007.npz"
    
    if os.path.exists(sample_file):
        print("Visualizing single file...")
        visualize_npz(sample_file, save_output=True)
    else:
        print(f"Sample file not found: {sample_file}")
    
    # Multiple files visualization (uncomment to use)
    """
    dataset_dir = "C:/Users/PC/Documents/Zain_data/mozambiqu flood predictor/dataset"
    
    # Get some flooded and non-flooded samples
    flooded_files = list(Path(dataset_dir, "flooded").glob("*.npz"))[:3]
    non_flooded_files = list(Path(dataset_dir, "non_flooded").glob("*.npz"))[:3]
    
    all_files = flooded_files + non_flooded_files
    
    if all_files:
        visualize_multiple(all_files, save_output=True)
    else:
        print("No NPZ files found in dataset directory")
    """
