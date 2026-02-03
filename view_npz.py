"""
Simple NPZ file viewer - displays contents of a sample
"""

import numpy as np

# Load the sample
sample_path = r"C:\Users\PC\Documents\Zain_data\mozambiqu flood predictor\dataset\non_flooded\seq0_img003.npz"

print("=" * 80)
print("NPZ FILE INSPECTION")
print("=" * 80)
print(f"\nFile: {sample_path.split('\\')[-1]}")

# Load data
data = np.load(sample_path)
combined = data['combined']

# Extract channels
vv = combined[:, :, 0]
vh = combined[:, :, 1]

print(f"\n{'STRUCTURE':-^80}")
print(f"Keys in NPZ file: {list(data.keys())}")
print(f"Array shape: {combined.shape} (Height, Width, Channels)")
print(f"Data type: {combined.dtype}")
print(f"File size: {combined.nbytes / 1024 / 1024:.2f} MB")

print(f"\n{'VV POLARIZATION (Channel 0)':-^80}")
print(f"Min value:     {vv.min():>10.4f}")
print(f"Max value:     {vv.max():>10.4f}")
print(f"Mean value:    {vv.mean():>10.4f}")
print(f"Std deviation: {vv.std():>10.4f}")
print(f"Non-zero pixels: {np.count_nonzero(vv):,} / {vv.size:,} ({np.count_nonzero(vv)/vv.size*100:.1f}%)")

print(f"\n{'VH POLARIZATION (Channel 1)':-^80}")
print(f"Min value:     {vh.min():>10.4f}")
print(f"Max value:     {vh.max():>10.4f}")
print(f"Mean value:    {vh.mean():>10.4f}")
print(f"Std deviation: {vh.std():>10.4f}")
print(f"Non-zero pixels: {np.count_nonzero(vh):,} / {vh.size:,} ({np.count_nonzero(vh)/vh.size*100:.1f}%)")

# Valid pixels
valid_mask = (vv != 0) | (vh != 0)
valid_pct = np.sum(valid_mask) / valid_mask.size * 100

print(f"\n{'QUALITY METRICS':-^80}")
print(f"Valid pixels (non-zero in at least one channel): {np.sum(valid_mask):,} ({valid_pct:.1f}%)")
print(f"NoData pixels (zero in both channels):           {np.sum(~valid_mask):,} ({100-valid_pct:.1f}%)")
print(f"Quality threshold: ≥60% ✓ PASSED" if valid_pct >= 60 else f"Quality threshold: ≥60% ✗ FAILED")

print(f"\n{'SAMPLE DATA (Top-left 5x5 corner)':-^80}")
print("\nVV Channel:")
print(vv[:5, :5])
print("\nVH Channel:")
print(vh[:5, :5])

print(f"\n{'USAGE EXAMPLE':-^80}")
print("""
# Load in your code:
import numpy as np
data = np.load('seq0140_img010.npz')
combined = data['combined']  # Shape: (521, 550, 2)

# Extract channels:
vv = combined[:, :, 0]  # VV polarization
vh = combined[:, :, 1]  # VH polarization

# Or for PyTorch (convert to C, H, W format):
import torch
image = torch.from_numpy(combined).permute(2, 0, 1).float()
# Shape: (2, 521, 550)
""")

print("=" * 80)
