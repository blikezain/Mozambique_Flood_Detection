"""
Quick script to inspect an NPZ sample file
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Load a flooded sample
sample_path = Path(r"C:\Users\PC\Documents\Zain_data\mozambiqu flood predictor\dataset\flooded\seq0140_img010.npz")

print("=" * 80)
print(f"INSPECTING: {sample_path.name}")
print("=" * 80)

# Load the data
data = np.load(sample_path)

print("\n📦 NPZ File Contents:")
print(f"   Keys: {list(data.keys())}")

# Extract the combined array
combined = data['combined']

print(f"\n📊 Combined Array:")
print(f"   Shape: {combined.shape}")
print(f"   Data type: {combined.dtype}")
print(f"   Memory size: {combined.nbytes / 1024 / 1024:.2f} MB")

# Extract VV and VH channels
vv = combined[:, :, 0]
vh = combined[:, :, 1]

print(f"\n📡 VV Polarization (Channel 0):")
print(f"   Min: {vv.min():.4f}")
print(f"   Max: {vv.max():.4f}")
print(f"   Mean: {vv.mean():.4f}")
print(f"   Std: {vv.std():.4f}")
print(f"   Non-zero pixels: {np.count_nonzero(vv):,} ({np.count_nonzero(vv)/vv.size*100:.1f}%)")

print(f"\n📡 VH Polarization (Channel 1):")
print(f"   Min: {vh.min():.4f}")
print(f"   Max: {vh.max():.4f}")
print(f"   Mean: {vh.mean():.4f}")
print(f"   Std: {vh.std():.4f}")
print(f"   Non-zero pixels: {np.count_nonzero(vh):,} ({np.count_nonzero(vh)/vh.size*100:.1f}%)")

# Calculate valid pixels (non-zero in at least one channel)
valid_mask = (vv != 0) | (vh != 0)
valid_pct = np.sum(valid_mask) / valid_mask.size * 100

print(f"\n✅ Valid Pixels:")
print(f"   Valid pixels: {np.sum(valid_mask):,} ({valid_pct:.1f}%)")
print(f"   NoData pixels: {np.sum(~valid_mask):,} ({100-valid_pct:.1f}%)")

# Show a small sample of the data
print(f"\n🔍 Sample Data (top-left 5x5 corner):")
print(f"\n   VV Channel:")
print(vv[:5, :5])
print(f"\n   VH Channel:")
print(vh[:5, :5])

# Create visualization
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# VV channel
im1 = axes[0, 0].imshow(vv, cmap='gray', vmin=vv.min(), vmax=vv.max())
axes[0, 0].set_title(f'VV Polarization\nRange: [{vv.min():.2f}, {vv.max():.2f}]', fontsize=12, fontweight='bold')
axes[0, 0].axis('off')
plt.colorbar(im1, ax=axes[0, 0], fraction=0.046, pad=0.04)

# VH channel
im2 = axes[0, 1].imshow(vh, cmap='gray', vmin=vh.min(), vmax=vh.max())
axes[0, 1].set_title(f'VH Polarization\nRange: [{vh.min():.2f}, {vh.max():.2f}]', fontsize=12, fontweight='bold')
axes[0, 1].axis('off')
plt.colorbar(im2, ax=axes[0, 1], fraction=0.046, pad=0.04)

# Valid pixel mask
im3 = axes[1, 0].imshow(valid_mask, cmap='RdYlGn', vmin=0, vmax=1)
axes[1, 0].set_title(f'Valid Pixel Mask\nValid: {valid_pct:.1f}%', fontsize=12, fontweight='bold')
axes[1, 0].axis('off')
plt.colorbar(im3, ax=axes[1, 0], fraction=0.046, pad=0.04, ticks=[0, 1], 
             label='0=NoData, 1=Valid')

# VV/VH ratio (where both are non-zero)
ratio = np.zeros_like(vv)
both_valid = (vv != 0) & (vh != 0)
ratio[both_valid] = vv[both_valid] / (vh[both_valid] + 1e-10)
im4 = axes[1, 1].imshow(ratio, cmap='viridis', vmin=0, vmax=np.percentile(ratio[both_valid], 95))
axes[1, 1].set_title(f'VV/VH Ratio\n(where both channels valid)', fontsize=12, fontweight='bold')
axes[1, 1].axis('off')
plt.colorbar(im4, ax=axes[1, 1], fraction=0.046, pad=0.04)

plt.suptitle(f'Sample: {sample_path.name}\nShape: {combined.shape} | Type: FLOODED', 
             fontsize=14, fontweight='bold', y=0.98)
plt.tight_layout()

output_path = Path(r"C:\Users\PC\Documents\Zain_data\mozambiqu flood predictor\dataset\sample_inspection.png")
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\n💾 Visualization saved to: {output_path}")

print("\n" + "=" * 80)
print("✅ INSPECTION COMPLETE")
print("=" * 80)
