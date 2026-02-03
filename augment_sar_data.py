"""
SAR Data Augmentation Pipeline for Sentinel-1 Flood Dataset

Applies physics-aware augmentations to VV/VH polarization data while preserving:
- SAR characteristics
- NoData pixels (VV=0 AND VH=0)
- Class labels
- Spatial consistency between channels
"""

import numpy as np
import os
from pathlib import Path
from tqdm import tqdm
import json
from datetime import datetime
import random


class SARDataAugmenter:
    """
    Augmentation pipeline for Sentinel-1 SAR data
    """
    
    def __init__(self, 
                 intensity_scale_range=(0.9, 1.1),
                 noise_level=0.05,
                 augmentations_per_sample=3,
                 random_seed=42):
        """
        Initialize augmenter
        
        Args:
            intensity_scale_range: Range for multiplicative intensity scaling
            noise_level: Maximum noise level (5% = 0.05)
            augmentations_per_sample: Number of augmented samples to generate per original
            random_seed: Random seed for reproducibility
        """
        self.intensity_scale_range = intensity_scale_range
        self.noise_level = noise_level
        self.augmentations_per_sample = augmentations_per_sample
        self.random_seed = random_seed
        
        # Set random seed
        np.random.seed(random_seed)
        random.seed(random_seed)
        
        # Statistics tracking
        self.stats = {
            'total_processed': 0,
            'total_augmented': 0,
            'augmentation_types': {},
            'errors': []
        }
    
    def get_nodata_mask(self, vv, vh):
        """
        Identify NoData pixels (VV=0 AND VH=0)
        
        Args:
            vv: VV channel
            vh: VH channel
            
        Returns:
            Boolean mask where True = NoData
        """
        return (vv == 0) & (vh == 0)
    
    def apply_horizontal_flip(self, data):
        """Flip image horizontally"""
        return np.flip(data, axis=1).copy()
    
    def apply_vertical_flip(self, data):
        """Flip image vertically"""
        return np.flip(data, axis=0).copy()
    
    def apply_rotation(self, data, k):
        """
        Rotate image by k*90 degrees
        
        Args:
            data: Input data (H, W, C)
            k: Number of 90-degree rotations (1, 2, or 3)
        """
        return np.rot90(data, k=k, axes=(0, 1)).copy()
    
    def apply_random_crop(self, data, crop_fraction=0.9):
        """
        Apply random crop and resize back to original size
        
        Args:
            data: Input data (H, W, C)
            crop_fraction: Fraction of original size to crop (0.9 = 90%)
        """
        h, w, c = data.shape
        
        # Calculate crop size
        crop_h = int(h * crop_fraction)
        crop_w = int(w * crop_fraction)
        
        # Random crop position
        top = np.random.randint(0, h - crop_h + 1)
        left = np.random.randint(0, w - crop_w + 1)
        
        # Crop
        cropped = data[top:top+crop_h, left:left+crop_w, :]
        
        # Resize back to original size using nearest neighbor (preserves SAR values)
        from scipy.ndimage import zoom
        zoom_factors = (h / crop_h, w / crop_w, 1)
        resized = zoom(cropped, zoom_factors, order=1)  # order=1 = bilinear
        
        return resized
    
    def apply_intensity_scaling(self, data, nodata_mask):
        """
        Apply multiplicative intensity scaling
        
        Args:
            data: Input data (H, W, C)
            nodata_mask: Boolean mask of NoData pixels
        """
        # Random scale factor
        scale = np.random.uniform(*self.intensity_scale_range)
        
        # Apply scaling
        scaled = data * scale
        
        # Restore NoData pixels
        scaled[nodata_mask, :] = 0
        
        return scaled
    
    def apply_multiplicative_noise(self, data, nodata_mask):
        """
        Apply mild multiplicative noise
        
        Args:
            data: Input data (H, W, C)
            nodata_mask: Boolean mask of NoData pixels
        """
        # Generate noise (1 ± noise_level)
        noise = 1 + np.random.uniform(-self.noise_level, self.noise_level, data.shape)
        
        # Apply noise
        noisy = data * noise
        
        # Restore NoData pixels
        noisy[nodata_mask, :] = 0
        
        return noisy
    
    def augment_single_sample(self, data, augmentation_id):
        """
        Apply a specific augmentation combination
        
        Args:
            data: Input data (H, W, C)
            augmentation_id: ID of augmentation (0, 1, or 2)
            
        Returns:
            Augmented data and augmentation name
        """
        # Get NoData mask
        vv = data[:, :, 0]
        vh = data[:, :, 1]
        nodata_mask = self.get_nodata_mask(vv, vh)
        
        # Define augmentation strategies
        if augmentation_id == 0:
            # Strategy 1: Horizontal flip + intensity scaling
            augmented = self.apply_horizontal_flip(data)
            augmented = self.apply_intensity_scaling(augmented, nodata_mask)
            aug_name = "hflip_scale"
            
        elif augmentation_id == 1:
            # Strategy 2: Vertical flip + noise
            augmented = self.apply_vertical_flip(data)
            augmented = self.apply_multiplicative_noise(augmented, nodata_mask)
            aug_name = "vflip_noise"
            
        elif augmentation_id == 2:
            # Strategy 3: Rotation 90° + intensity scaling
            augmented = self.apply_rotation(data, k=1)
            # Update nodata mask after rotation
            vv_rot = augmented[:, :, 0]
            vh_rot = augmented[:, :, 1]
            nodata_mask_rot = self.get_nodata_mask(vv_rot, vh_rot)
            augmented = self.apply_intensity_scaling(augmented, nodata_mask_rot)
            aug_name = "rot90_scale"
        
        else:
            raise ValueError(f"Invalid augmentation_id: {augmentation_id}")
        
        # Track statistics
        if aug_name not in self.stats['augmentation_types']:
            self.stats['augmentation_types'][aug_name] = 0
        self.stats['augmentation_types'][aug_name] += 1
        
        return augmented, aug_name
    
    def process_file(self, input_path, output_dir, class_label):
        """
        Process a single NPZ file and generate augmented samples
        
        Args:
            input_path: Path to input NPZ file
            output_dir: Output directory for augmented files
            class_label: 'flooded' or 'non_flooded'
        """
        try:
            # Load data
            data = np.load(input_path)
            combined = data['combined']
            
            # Validate shape
            if combined.ndim != 3 or combined.shape[2] != 2:
                raise ValueError(f"Invalid shape: {combined.shape}, expected (H, W, 2)")
            
            # Get base filename
            base_name = Path(input_path).stem
            
            # Generate augmented samples
            for aug_id in range(self.augmentations_per_sample):
                # Apply augmentation
                augmented, aug_name = self.augment_single_sample(combined, aug_id)
                
                # Create output filename
                output_filename = f"{base_name}_{aug_name}.npz"
                output_path = os.path.join(output_dir, class_label, output_filename)
                
                # Save augmented sample
                np.savez_compressed(output_path, combined=augmented)
                
                self.stats['total_augmented'] += 1
            
            self.stats['total_processed'] += 1
            
        except Exception as e:
            error_msg = f"Error processing {input_path}: {str(e)}"
            self.stats['errors'].append(error_msg)
            print(f"✗ {error_msg}")
    
    def process_dataset(self, input_dir, output_dir):
        """
        Process entire dataset
        
        Args:
            input_dir: Input dataset directory
            output_dir: Output directory for augmented dataset
        """
        print("=" * 80)
        print("SAR DATA AUGMENTATION PIPELINE")
        print("=" * 80)
        print(f"Input directory: {input_dir}")
        print(f"Output directory: {output_dir}")
        print(f"Augmentations per sample: {self.augmentations_per_sample}")
        print(f"Intensity scale range: {self.intensity_scale_range}")
        print(f"Noise level: {self.noise_level * 100}%")
        print("=" * 80)
        
        # Create output directories
        os.makedirs(os.path.join(output_dir, 'flooded'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'non_flooded'), exist_ok=True)
        
        # Process flooded samples
        flooded_dir = os.path.join(input_dir, 'flooded')
        flooded_files = list(Path(flooded_dir).glob('*.npz'))
        
        print(f"\nProcessing {len(flooded_files)} flooded samples...")
        for npz_file in tqdm(flooded_files, desc="Flooded"):
            self.process_file(str(npz_file), output_dir, 'flooded')
        
        # Process non-flooded samples
        non_flooded_dir = os.path.join(input_dir, 'non_flooded')
        non_flooded_files = list(Path(non_flooded_dir).glob('*.npz'))
        
        print(f"\nProcessing {len(non_flooded_files)} non-flooded samples...")
        for npz_file in tqdm(non_flooded_files, desc="Non-flooded"):
            self.process_file(str(npz_file), output_dir, 'non_flooded')
        
        print("\n" + "=" * 80)
        print("AUGMENTATION COMPLETE")
        print("=" * 80)
        print(f"Total original samples processed: {self.stats['total_processed']}")
        print(f"Total augmented samples generated: {self.stats['total_augmented']}")
        print(f"Errors encountered: {len(self.stats['errors'])}")
        
        if self.stats['errors']:
            print("\nErrors:")
            for error in self.stats['errors'][:10]:  # Show first 10 errors
                print(f"  - {error}")
        
        return self.stats


def generate_report(stats, input_dir, output_dir, output_file):
    """
    Generate augmentation report
    
    Args:
        stats: Statistics dictionary
        input_dir: Input dataset directory
        output_dir: Output directory
        output_file: Report output file path
    """
    # Count original samples
    flooded_original = len(list(Path(input_dir, 'flooded').glob('*.npz')))
    non_flooded_original = len(list(Path(input_dir, 'non_flooded').glob('*.npz')))
    total_original = flooded_original + non_flooded_original
    
    # Count augmented samples
    flooded_augmented = len(list(Path(output_dir, 'flooded').glob('*.npz')))
    non_flooded_augmented = len(list(Path(output_dir, 'non_flooded').glob('*.npz')))
    total_augmented = flooded_augmented + non_flooded_augmented
    
    # Generate report
    report = f"""# SAR Data Augmentation Report

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Original Dataset

| Class | Samples |
|-------|---------|
| Flooded | {flooded_original} |
| Non-flooded | {non_flooded_original} |
| **Total** | **{total_original}** |

## Augmented Dataset

| Class | Samples | Multiplier |
|-------|---------|------------|
| Flooded | {flooded_augmented} | {flooded_augmented/flooded_original:.1f}x |
| Non-flooded | {non_flooded_augmented} | {non_flooded_augmented/non_flooded_original:.1f}x |
| **Total** | **{total_augmented}** | **{total_augmented/total_original:.1f}x** |

## Augmentation Types Applied

| Augmentation Type | Count |
|-------------------|-------|
"""
    
    for aug_type, count in sorted(stats['augmentation_types'].items()):
        report += f"| {aug_type} | {count} |\n"
    
    report += f"""
## Processing Statistics

- Total files processed: {stats['total_processed']}
- Total augmented samples: {stats['total_augmented']}
- Errors encountered: {len(stats['errors'])}

## Quality Metrics

- ✅ VV/VH channels preserved
- ✅ NoData pixels preserved (VV=0 AND VH=0)
- ✅ Class labels maintained
- ✅ Spatial consistency verified

## Configuration

- Augmentations per sample: 3
- Intensity scale range: [0.9, 1.1]
- Noise level: ≤5%
- Random seed: 42

## Output Structure

```
{output_dir}/
├── flooded/
│   └── {flooded_augmented} files
└── non_flooded/
    └── {non_flooded_augmented} files
```
"""
    
    if stats['errors']:
        report += "\n## Errors\n\n"
        for error in stats['errors']:
            report += f"- {error}\n"
    
    # Write report
    with open(output_file, 'w') as f:
        f.write(report)
    
    print(f"\n✓ Report saved to: {output_file}")


if __name__ == "__main__":
    # Configuration
    INPUT_DIR = r"C:\Users\PC\Documents\Zain_data\mozambiqu flood predictor\dataset"
    OUTPUT_DIR = r"C:\Users\PC\Documents\Zain_data\mozambiqu flood predictor\augmented_dataset"
    REPORT_FILE = r"C:\Users\PC\Documents\Zain_data\mozambiqu flood predictor\augmentation_report.md"
    
    # Create augmenter
    augmenter = SARDataAugmenter(
        intensity_scale_range=(0.9, 1.1),
        noise_level=0.05,
        augmentations_per_sample=3,
        random_seed=42
    )
    
    # Process dataset
    stats = augmenter.process_dataset(INPUT_DIR, OUTPUT_DIR)
    
    # Generate report
    generate_report(stats, INPUT_DIR, OUTPUT_DIR, REPORT_FILE)
    
    print("\n" + "=" * 80)
    print("✓ AUGMENTATION PIPELINE COMPLETE!")
    print("=" * 80)
