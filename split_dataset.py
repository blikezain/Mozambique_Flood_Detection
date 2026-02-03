# -*- coding: utf-8 -*-
"""
Sentinel-1 SAR Flood Dataset Splitter

This script splits the cleaned and augmented Sentinel-1 SAR flood dataset into
training, validation, and test sets while respecting sequence integrity and
maintaining class distribution ratios.

Key Features:
- Maintains sequence integrity (all images from same sequence stay together)
- Splits by sequences, not individual images
- Maintains approximate class distribution (flooded/non-flooded ratio)
- Generates comprehensive split report
- Handles augmented samples (if present, they go only in training set)
"""

import os
import shutil
import numpy as np
from pathlib import Path
from collections import defaultdict
from datetime import datetime
import json


class DatasetSplitter:
    def __init__(self, dataset_dir, output_dir, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15):
        """
        Initialize the dataset splitter.
        
        Args:
            dataset_dir: Path to the dataset directory containing flooded/ and non_flooded/
            output_dir: Path to output directory for split dataset
            train_ratio: Proportion of sequences for training (default: 0.70)
            val_ratio: Proportion of sequences for validation (default: 0.15)
            test_ratio: Proportion of sequences for testing (default: 0.15)
        """
        self.dataset_dir = Path(dataset_dir)
        self.output_dir = Path(output_dir)
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        
        # Verify ratios sum to 1.0
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Train, val, and test ratios must sum to 1.0"
        
        # Directory structure
        self.flooded_dir = self.dataset_dir / "flooded"
        self.non_flooded_dir = self.dataset_dir / "non_flooded"
        
        # Statistics
        self.stats = {
            'sequences': defaultdict(lambda: defaultdict(int)),
            'images': defaultdict(lambda: defaultdict(int)),
            'split_info': {}
        }
    
    def extract_sequence_id(self, filename):
        """
        Extract sequence ID from filename.
        
        Filename format: seqXXXX_imgYYY.npz
        Returns: sequence ID (e.g., '0140')
        """
        # Remove extension and split by underscore
        parts = filename.replace('.npz', '').split('_')
        if len(parts) >= 2 and parts[0].startswith('seq'):
            return parts[0].replace('seq', '')
        return None
    
    def is_augmented(self, filename):
        """
        Check if a file is augmented based on naming convention.
        
        Augmented files typically have suffixes like '_aug', '_flip', '_rot', etc.
        Adjust this logic based on your augmentation naming scheme.
        """
        # Check for common augmentation indicators
        aug_indicators = ['_aug', '_flip', '_rot', '_noise', '_bright']
        return any(indicator in filename.lower() for indicator in aug_indicators)
    
    def organize_by_sequence(self):
        """
        Organize all files by sequence ID and class.
        
        Returns:
            dict: {class: {sequence_id: [list of files]}}
        """
        sequences = {
            'flooded': defaultdict(list),
            'non_flooded': defaultdict(list)
        }
        
        # Process flooded images
        for file in sorted(self.flooded_dir.glob('*.npz')):
            seq_id = self.extract_sequence_id(file.name)
            if seq_id:
                sequences['flooded'][seq_id].append(file)
        
        # Process non-flooded images
        for file in sorted(self.non_flooded_dir.glob('*.npz')):
            seq_id = self.extract_sequence_id(file.name)
            if seq_id:
                sequences['non_flooded'][seq_id].append(file)
        
        return sequences
    
    def split_sequences(self, sequences):
        """
        Split sequences into train, val, and test sets.
        
        Args:
            sequences: dict of {class: {sequence_id: [files]}}
        
        Returns:
            dict: {split: {class: {sequence_id: [files]}}}
        """
        splits = {
            'train': {'flooded': {}, 'non_flooded': {}},
            'val': {'flooded': {}, 'non_flooded': {}},
            'test': {'flooded': {}, 'non_flooded': {}}
        }
        
        # Process each class separately to maintain class distribution
        for class_name in ['flooded', 'non_flooded']:
            seq_ids = sorted(sequences[class_name].keys())
            num_sequences = len(seq_ids)
            
            # Calculate split indices
            train_end = int(num_sequences * self.train_ratio)
            val_end = train_end + int(num_sequences * self.val_ratio)
            
            # Shuffle sequences for random split (with fixed seed for reproducibility)
            np.random.seed(42)
            shuffled_seq_ids = np.random.permutation(seq_ids)
            
            # Split sequences
            train_seqs = shuffled_seq_ids[:train_end]
            val_seqs = shuffled_seq_ids[train_end:val_end]
            test_seqs = shuffled_seq_ids[val_end:]
            
            # Assign sequences to splits
            for seq_id in train_seqs:
                splits['train'][class_name][seq_id] = sequences[class_name][seq_id]
            
            for seq_id in val_seqs:
                # Filter out augmented samples from val
                original_files = [f for f in sequences[class_name][seq_id] 
                                 if not self.is_augmented(f.name)]
                if original_files:
                    splits['val'][class_name][seq_id] = original_files
            
            for seq_id in test_seqs:
                # Filter out augmented samples from test
                original_files = [f for f in sequences[class_name][seq_id] 
                                 if not self.is_augmented(f.name)]
                if original_files:
                    splits['test'][class_name][seq_id] = original_files
            
            # Store statistics
            self.stats['sequences'][class_name]['train'] = len(train_seqs)
            self.stats['sequences'][class_name]['val'] = len(val_seqs)
            self.stats['sequences'][class_name]['test'] = len(test_seqs)
            self.stats['sequences'][class_name]['total'] = num_sequences
        
        return splits
    
    def copy_files(self, splits):
        """
        Copy files to their respective split directories.
        
        Args:
            splits: dict of {split: {class: {sequence_id: [files]}}}
        """
        print("\nCopying files to split directories...")
        
        for split_name in ['train', 'val', 'test']:
            for class_name in ['flooded', 'non_flooded']:
                # Create output directory
                output_class_dir = self.output_dir / split_name / class_name
                output_class_dir.mkdir(parents=True, exist_ok=True)
                
                # Copy files
                file_count = 0
                for seq_id, files in splits[split_name][class_name].items():
                    for file_path in files:
                        dest_path = output_class_dir / file_path.name
                        shutil.copy2(file_path, dest_path)
                        file_count += 1
                
                # Store statistics
                self.stats['images'][class_name][split_name] = file_count
                
                print(f"  {split_name}/{class_name}: {file_count} files copied")
    
    def generate_report(self):
        """
        Generate a comprehensive split report.
        """
        report_path = self.output_dir / "split_report.txt"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("SENTINEL-1 SAR FLOOD DATASET SPLIT REPORT\n")
            f.write("=" * 80 + "\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Split ratios
            f.write("SPLIT CONFIGURATION\n")
            f.write("-" * 80 + "\n")
            f.write(f"Train ratio:      {self.train_ratio:.1%}\n")
            f.write(f"Validation ratio: {self.val_ratio:.1%}\n")
            f.write(f"Test ratio:       {self.test_ratio:.1%}\n\n")
            
            # Sequence statistics
            f.write("SEQUENCE DISTRIBUTION\n")
            f.write("-" * 80 + "\n")
            for class_name in ['flooded', 'non_flooded']:
                f.write(f"\n{class_name.upper()} CLASS:\n")
                f.write(f"  Total sequences:      {self.stats['sequences'][class_name]['total']}\n")
                f.write(f"  Train sequences:      {self.stats['sequences'][class_name]['train']} "
                       f"({self.stats['sequences'][class_name]['train']/self.stats['sequences'][class_name]['total']:.1%})\n")
                f.write(f"  Validation sequences: {self.stats['sequences'][class_name]['val']} "
                       f"({self.stats['sequences'][class_name]['val']/self.stats['sequences'][class_name]['total']:.1%})\n")
                f.write(f"  Test sequences:       {self.stats['sequences'][class_name]['test']} "
                       f"({self.stats['sequences'][class_name]['test']/self.stats['sequences'][class_name]['total']:.1%})\n")
            
            # Image statistics
            f.write("\n" + "=" * 80 + "\n")
            f.write("IMAGE DISTRIBUTION\n")
            f.write("-" * 80 + "\n")
            
            total_images = {
                'train': 0,
                'val': 0,
                'test': 0
            }
            
            for class_name in ['flooded', 'non_flooded']:
                f.write(f"\n{class_name.upper()} CLASS:\n")
                train_count = self.stats['images'][class_name]['train']
                val_count = self.stats['images'][class_name]['val']
                test_count = self.stats['images'][class_name]['test']
                class_total = train_count + val_count + test_count
                
                f.write(f"  Train images:      {train_count} ({train_count/class_total:.1%})\n")
                f.write(f"  Validation images: {val_count} ({val_count/class_total:.1%})\n")
                f.write(f"  Test images:       {test_count} ({test_count/class_total:.1%})\n")
                f.write(f"  Total images:      {class_total}\n")
                
                total_images['train'] += train_count
                total_images['val'] += val_count
                total_images['test'] += test_count
            
            # Overall statistics
            f.write("\n" + "=" * 80 + "\n")
            f.write("OVERALL STATISTICS\n")
            f.write("-" * 80 + "\n")
            grand_total = sum(total_images.values())
            f.write(f"Total train images:      {total_images['train']} ({total_images['train']/grand_total:.1%})\n")
            f.write(f"Total validation images: {total_images['val']} ({total_images['val']/grand_total:.1%})\n")
            f.write(f"Total test images:       {total_images['test']} ({total_images['test']/grand_total:.1%})\n")
            f.write(f"Grand total:             {grand_total}\n\n")
            
            # Class distribution per split
            f.write("CLASS DISTRIBUTION PER SPLIT\n")
            f.write("-" * 80 + "\n")
            for split_name in ['train', 'val', 'test']:
                flooded_count = self.stats['images']['flooded'][split_name]
                non_flooded_count = self.stats['images']['non_flooded'][split_name]
                split_total = flooded_count + non_flooded_count
                
                f.write(f"\n{split_name.upper()} SET:\n")
                f.write(f"  Flooded:     {flooded_count} ({flooded_count/split_total:.1%})\n")
                f.write(f"  Non-flooded: {non_flooded_count} ({non_flooded_count/split_total:.1%})\n")
                f.write(f"  Total:       {split_total}\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("DIRECTORY STRUCTURE\n")
            f.write("-" * 80 + "\n")
            f.write(f"{self.output_dir}/\n")
            f.write("├── train/\n")
            f.write("│   ├── flooded/\n")
            f.write("│   └── non_flooded/\n")
            f.write("├── val/\n")
            f.write("│   ├── flooded/\n")
            f.write("│   └── non_flooded/\n")
            f.write("└── test/\n")
            f.write("    ├── flooded/\n")
            f.write("    └── non_flooded/\n")
            f.write("\n" + "=" * 80 + "\n")
        
        print(f"\nReport saved to: {report_path}")
        return report_path
    
    def run(self):
        """
        Execute the complete dataset splitting process.
        """
        print("=" * 80)
        print("SENTINEL-1 SAR FLOOD DATASET SPLITTER")
        print("=" * 80)
        print(f"\nDataset directory: {self.dataset_dir}")
        print(f"Output directory:  {self.output_dir}")
        print(f"Split ratios: Train={self.train_ratio:.0%}, Val={self.val_ratio:.0%}, Test={self.test_ratio:.0%}\n")
        
        # Step 1: Organize files by sequence
        print("Step 1: Organizing files by sequence...")
        sequences = self.organize_by_sequence()
        
        flooded_seqs = len(sequences['flooded'])
        non_flooded_seqs = len(sequences['non_flooded'])
        total_seqs = flooded_seqs + non_flooded_seqs
        
        print(f"  Found {total_seqs} sequences:")
        print(f"    - Flooded: {flooded_seqs} sequences")
        print(f"    - Non-flooded: {non_flooded_seqs} sequences")
        
        # Step 2: Split sequences
        print("\nStep 2: Splitting sequences into train/val/test...")
        splits = self.split_sequences(sequences)
        
        # Step 3: Copy files
        print("\nStep 3: Copying files to split directories...")
        self.copy_files(splits)
        
        # Step 4: Generate report
        print("\nStep 4: Generating split report...")
        report_path = self.generate_report()
        
        print("\n" + "=" * 80)
        print("DATASET SPLIT COMPLETE!")
        print("=" * 80)
        print(f"\nSplit dataset location: {self.output_dir}")
        print(f"Report location: {report_path}")
        
        return self.stats


def main():
    """
    Main execution function.
    """
    # Configuration
    DATASET_DIR = r"c:\Users\PC\Documents\Zain_data\mozambiqu flood predictor\dataset"
    OUTPUT_DIR = r"c:\Users\PC\Documents\Zain_data\mozambiqu flood predictor\dataset_split"
    
    # Split ratios
    TRAIN_RATIO = 0.70
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    
    # Create splitter and run
    splitter = DatasetSplitter(
        dataset_dir=DATASET_DIR,
        output_dir=OUTPUT_DIR,
        train_ratio=TRAIN_RATIO,
        val_ratio=VAL_RATIO,
        test_ratio=TEST_RATIO
    )
    
    stats = splitter.run()
    
    # Print summary
    print("\nSUMMARY:")
    print(f"  Total sequences processed: {sum(stats['sequences']['flooded'].values()) + sum(stats['sequences']['non_flooded'].values())}")
    print(f"  Total images copied: {sum(stats['images']['flooded'].values()) + sum(stats['images']['non_flooded'].values())}")


if __name__ == "__main__":
    main()
