import os
import json
import torch
import numpy as np
from pathlib import Path
import logging

from birds_distillation_edge.data import create_combined_dataset

logger = logging.getLogger(__name__)

class FilteredDistillationDataset:
    """
    Dataset wrapper that filters and remaps classes for both hard and soft labels.
    This allows training on a subset of classes with proper index remapping.
    """
    
    def __init__(self, base_distillation_dataset, class_mapping, target_classes, target_soft_labels_info):
        """
        Initialize filtered distillation dataset.
        
        Args:
            base_distillation_dataset: The underlying DistillationBirdSoundDataset
            class_mapping: Dict mapping original class indices to new filtered indices
            target_classes: List of target class names (filtered)
            target_soft_labels_info: Info about the filtered soft labels
        """
        self.base_dataset = base_distillation_dataset
        self.class_mapping = class_mapping  # {original_idx: new_idx}
        self.target_classes = target_classes
        self.target_soft_labels_info = target_soft_labels_info
        self.num_classes = len(target_classes)
        
        # Create reverse mapping for filtering soft labels
        self.soft_label_indices = list(class_mapping.keys())  # Original indices to keep
        
        logger.info(f"FilteredDistillationDataset initialized:")
        logger.info(f"  Base dataset samples: {len(self.base_dataset)}")
        logger.info(f"  Filtered to {self.num_classes} classes")
        logger.info(f"  Class mapping: {self.class_mapping}")
        logger.info(f"  Soft label indices to keep: {self.soft_label_indices}")
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        """
        Get item with filtered and remapped hard and soft labels.
        
        Returns:
            tuple: (audio_tensor, remapped_hard_label, filtered_soft_label_tensor)
        """
        # Get base item
        audio, original_hard_label, original_soft_label = self.base_dataset[idx]
        
        # Check if this sample's class is in our filtered classes
        if isinstance(original_hard_label, torch.Tensor):
            original_hard_label = original_hard_label.item()
        
        if original_hard_label not in self.class_mapping:
            # This sample's class is not in our filtered set
            # This should be rare if the underlying dataset is properly constructed
            # but can happen with certain dataset configurations
            logger.info(f"Warning: Sample {idx} has class {original_hard_label} not in filtered classes")
            logger.info(f"Available class mapping: {self.class_mapping}")
            # Return a "skip" marker that can be handled by the training loop
            return None
        else:
            # Remap the hard label
            remapped_hard_label = self.class_mapping[original_hard_label]
        
        # Filter and normalize soft labels
        if isinstance(original_soft_label, torch.Tensor):
            original_soft_label = original_soft_label.numpy()
        
        # Extract only the soft label values for our target classes
        filtered_soft_label = original_soft_label[self.soft_label_indices]
        
        # Renormalize soft labels to sum to 1
        soft_label_sum = np.sum(filtered_soft_label)
        if soft_label_sum > 0:
            filtered_soft_label = filtered_soft_label / soft_label_sum
        else:
            # If all are zero, use uniform distribution
            filtered_soft_label = np.ones(len(filtered_soft_label)) / len(filtered_soft_label)
        
        filtered_soft_label_tensor = torch.from_numpy(filtered_soft_label.astype(np.float32))
        
        return audio, torch.tensor(remapped_hard_label, dtype=torch.long), filtered_soft_label_tensor
    
    def get_soft_labels_info(self):
        """Get information about filtered soft labels"""
        return self.target_soft_labels_info
    
    def get_classes(self):
        """Get list of filtered class names"""
        return self.target_classes


class DistillationBirdSoundDataset:
    """
    Dataset wrapper that combines dataset_factory functionality with soft labels
    for knowledge distillation training.
    """
    
    def __init__(self, soft_labels_path, **dataset_kwargs):
        """
        Initialize distillation dataset.
        
        Args:
            soft_labels_path: Path to directory containing soft_labels.json
            **dataset_kwargs: Arguments for dataset_factory.create_combined_dataset
        """
        self.soft_labels_path = Path(soft_labels_path)
        self.soft_labels_data = {}
        self.soft_labels_metadata = {}
        self.num_classes = 0  # Initialize
        
        # Load soft labels first
        self._load_soft_labels()

        # Remap teacher classes onto the classes actually trained on
        # (allowed_bird_classes order + trailing non-bird), matched by species name.
        self._build_class_remap(dataset_kwargs.get("bird_data_dir"),
                                dataset_kwargs.get("allowed_bird_classes"))
        
        # Create the underlying dataset using dataset_factory
        self.base_dataset = create_combined_dataset(**dataset_kwargs)
        
        logger.info(f"DistillationDataset initialized:")
        logger.info(f"  Base dataset samples: {len(self.base_dataset)}")
        logger.info(f"  Soft labels available: {len(self.soft_labels_data)}")
        logger.info(f"  Soft labels classes: {self.soft_labels_metadata.get('num_classes', 'Unknown')}")
    
    def _load_soft_labels(self):
        """Load soft labels from JSON file"""
        soft_labels_file = self.soft_labels_path / "soft_labels.json"
        metadata_file = self.soft_labels_path / "soft_labels_metadata.json"
        
        if not soft_labels_file.exists():
            raise FileNotFoundError(f"Soft labels file not found: {soft_labels_file}")
        
        if not metadata_file.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_file}")
        
        # Load soft labels
        with open(soft_labels_file, 'r') as f:
            self.soft_labels_data = json.load(f)
        
        # Load metadata
        with open(metadata_file, 'r') as f:
            self.soft_labels_metadata = json.load(f)
        
        # Set number of classes from metadata
        self.num_classes = self.soft_labels_metadata.get('num_classes')
        if not self.num_classes:
            raise ValueError("Could not find 'num_classes' in soft labels metadata.")
        
        logger.info(f"Loaded soft labels for {len(self.soft_labels_data)} files")
        logger.info(f"Teacher confidence threshold: {self.soft_labels_metadata.get('confidence_threshold', 'Unknown')}")
    
    @staticmethod
    def _norm(name):
        return str(name).replace('_', ' ').strip().lower()

    def _build_class_remap(self, bird_data_dir, allowed_bird_classes):
        """Select/reorder soft-label columns so they match the hard-label indices.

        Hard labels come from create_combined_dataset: index i = allowed_bird_classes[i],
        index len(allowed) = non-bird. Teacher columns follow metadata['target_species'].
        """
        self.teacher_num_classes = self.num_classes
        self.soft_label_indices = None
        teacher_species = self.soft_labels_metadata.get('target_species')
        if not teacher_species:
            logger.warning("No 'target_species' in soft label metadata: cannot remap classes.")
            return

        classes = list(allowed_bird_classes) if allowed_bird_classes else None
        if not classes and bird_data_dir and os.path.isdir(bird_data_dir):
            # Same discovery as create_combined_dataset
            classes = [d for d in os.listdir(bird_data_dir)
                       if os.path.isdir(os.path.join(bird_data_dir, d))]
        if not classes:
            return

        teacher_idx = {self._norm(n): i for i, n in enumerate(teacher_species)}
        missing = [c for c in classes if self._norm(c) not in teacher_idx]
        if missing:
            raise ValueError(
                f"Classes not present in soft labels {self.soft_labels_path}: {missing}. "
                "Re-run extract_soft_labels.py on a dataset containing these species."
            )
        non_bird = teacher_idx.get('non-bird')
        self.soft_label_indices = [teacher_idx[self._norm(c)] for c in classes]
        self.soft_label_indices.append(non_bird if non_bird is not None else -1)
        self.target_classes = list(classes) + ['non-bird']
        self.num_classes = len(self.target_classes)
        logger.info(f"Soft labels remapped from {self.teacher_num_classes} teacher classes "
                    f"to {self.num_classes} training classes")

    def _remap(self, soft_labels):
        if self.soft_label_indices is None:
            return soft_labels
        out = np.zeros(len(self.soft_label_indices), dtype=np.float32)
        for new_i, old_i in enumerate(self.soft_label_indices):
            if 0 <= old_i < len(soft_labels):
                out[new_i] = soft_labels[old_i]
        return out

    def _get_soft_label(self, file_path):
        """
        Get soft label for a given file path.
        
        Args:
            file_path: Absolute path to audio file
            
        Returns:
            numpy array of soft labels, or zeros if not found
        """
        # Convert absolute path to relative path (relative to dataset root)
        try:
            # Get relative path from the dataset
            if hasattr(self.base_dataset, 'root_dir'):
                rel_path = str(Path(file_path).relative_to(self.base_dataset.root_dir))
            else:
                # Fallback: extract relative path from file_path
                # Assuming structure: .../bird_sound_dataset/Species/file.wav
                parts = Path(file_path).parts
                if 'bird_sound_dataset' in parts:
                    dataset_idx = parts.index('bird_sound_dataset')
                    rel_path = str(Path(*parts[dataset_idx + 1:]))
                elif 'augmented_dataset' in parts:
                    # Handle non-bird files from augmented_dataset
                    dataset_idx = parts.index('augmented_dataset')
                    rel_path = str(Path(*parts[dataset_idx + 1:]))
                else:
                    # Last resort: just species/filename
                    rel_path = str(Path(*parts[-2:]))
            
            # Get soft labels
            if rel_path in self.soft_labels_data:
                soft_labels = np.array(self.soft_labels_data[rel_path], dtype=np.float32)
                
                # Ensure we have the correct number of classes
                if len(soft_labels) != self.teacher_num_classes:
                    # If somehow we have a different number of classes, pad or truncate
                    if len(soft_labels) < self.teacher_num_classes:
                        # Pad with zeros for missing classes
                        padded = np.zeros(self.teacher_num_classes, dtype=np.float32)
                        padded[:len(soft_labels)] = soft_labels
                        soft_labels = padded
                    else:
                        # Truncate if more than expected
                        soft_labels = soft_labels[:self.teacher_num_classes]
                        
            else:
                # Not found, create default soft labels (zero vector)
                soft_labels = np.zeros(self.teacher_num_classes, dtype=np.float32)

                # For non-bird files (from ESC-50, etc.), we can't make assumptions
                # about which index is the 'non-bird' class without more info.
                # The soft labels should ideally cover all files.
                # Here, we default to a zero vector, which is neutral.

                # Debug: print missing files occasionally
                if np.random.random() < 0.01:  # Print only 1% of missing files
                    logger.info(f"Warning: No soft labels found for {rel_path}")
                    logger.info(f"Using default: zero vector")
            
            return self._remap(soft_labels)
            
        except Exception as e:
            # Fallback based on file path
            logger.info(f"Error getting soft labels for {file_path}: {e}")
            soft_labels = np.zeros(self.num_classes, dtype=np.float32)
            return soft_labels
    
    def __getitem__(self, idx):
        """
        Get item with both hard and soft labels.
        
        Returns:
            tuple: (audio_tensor, hard_label, soft_label_tensor)
        """
        # Get base item (audio, hard_label)
        audio, hard_label = self.base_dataset[idx]
        
        # Get corresponding file path - handle ConcatDataset
        file_path = self._get_file_path(idx)
        
        # Get soft labels
        soft_labels = self._get_soft_label(file_path)
        soft_label_tensor = torch.from_numpy(soft_labels)
        
        return audio, hard_label, soft_label_tensor
    
    def _get_file_path(self, idx):
        """Get file path for a given index, handling ConcatDataset"""
        if hasattr(self.base_dataset, 'file_list'):
            # Simple case: direct BirdSoundDataset
            return self.base_dataset.file_list[idx]
        elif hasattr(self.base_dataset, 'datasets'):
            # ConcatDataset case: find which subdataset contains this index
            dataset_idx = 0
            current_idx = idx
            
            for dataset in self.base_dataset.datasets:
                if current_idx < len(dataset):
                    # Found the right dataset
                    if hasattr(dataset, 'file_list'):
                        return dataset.file_list[current_idx]
                    elif hasattr(dataset, 'dataset') and hasattr(dataset.dataset, 'file_list'):
                        # Subset or wrapper dataset
                        # Get the actual file index if it's a Subset
                        if hasattr(dataset, 'indices'):
                            actual_idx = dataset.indices[current_idx]
                            return dataset.dataset.file_list[actual_idx]
                        else:
                            return dataset.dataset.file_list[current_idx]
                    else:
                        # Unknown dataset type, generate a dummy path
                        return f"unknown_dataset_{dataset_idx}/sample_{current_idx}.wav"
                else:
                    # Move to next dataset
                    current_idx -= len(dataset)
                    dataset_idx += 1
            
            # Fallback if not found
            return f"unknown/sample_{idx}.wav"
        else:
            # Unknown dataset structure
            return f"unknown/sample_{idx}.wav"
    
    def get_soft_labels_info(self):
        """Get information about soft labels"""
        return {
            'num_classes': self.soft_labels_metadata.get('num_classes'),
            'target_species': self.soft_labels_metadata.get('target_species'),
            'confidence_threshold': self.soft_labels_metadata.get('confidence_threshold'),
            'total_files_with_soft_labels': len(self.soft_labels_data),
            'files_processed': self.soft_labels_metadata.get('total_files_processed')
        }
    
    def get_classes(self):
        """Get list of class names from the soft labels metadata."""
        if getattr(self, 'soft_label_indices', None) is not None:
            return self.target_classes
        # The source of truth for classes should be the teacher's labels.
        target_species = self.soft_labels_metadata.get('target_species')
        
        if not target_species or len(target_species) != self.num_classes:
            logger.info("Warning: 'target_species' in metadata doesn't match 'num_classes'. Falling back to generic names.")
            return [f"Class_{i}" for i in range(self.num_classes)]
            
        return target_species

    def __len__(self):
        """Return length of dataset"""
        return len(self.base_dataset)

def create_distillation_dataloader(config, soft_labels_path, split='train'):
    """
    Create a DataLoader for distillation training.
    
    Args:
        config: Dataset configuration
        soft_labels_path: Path to soft labels directory
        split: 'train', 'val', or 'test'
        
    Returns:
        torch.utils.data.DataLoader, dataset
    """
    from torch.utils.data import DataLoader
    
    # Map split names
    if split == 'train':
        subset = 'training'
    elif split == 'val':
        subset = 'validation'
    else:
        subset = 'testing'
    
    # Create distillation dataset - Reverted to manual mapping to fix TypeError
    dataset = DistillationBirdSoundDataset(
        soft_labels_path=soft_labels_path,
        # Parameters for dataset_factory.create_combined_dataset
        bird_data_dir=config.main_data_dir,
        esc50_dir=config.get('esc50_dir', 'ESC-50-master'),
        allowed_bird_classes=config.allowed_bird_classes,
        target_sr=config.sample_rate,
        clip_duration=config.clip_duration,
        subset=subset,
        validation_split=config.get('val_split', 0.15),
        test_split=config.get('test_split', 0.15),
        split_seed=config.get('seed', 42),
        use_augmentation=config.augmentation.enabled if split == 'train' else False,
        # Non-bird parameters for dataset_factory
        load_pregenerated_no_birds=config.get('load_pregenerated_no_birds', False),
        pregenerated_no_birds_dir=config.get('pregenerated_no_birds_dir', 'augmented_dataset/no_birds'),
        num_no_bird_samples=config.get('num_no_bird_samples', 100)
    )

    # Get DataLoader parameters from config with safe fallbacks
    # The config passed here is config.dataset, so we need to look for training parameters differently
    batch_size = config.get('batch_size', 16)  # Use dataset.batch_size if available, otherwise default to 16
    num_workers = config.get('num_workers', 0)
    pin_memory = config.get('pin_memory', False)
    
    # Log the DataLoader configuration for debugging
    logger.info(f"Creating {split} DataLoader with:")
    logger.info(f"  batch_size: {batch_size}")
    logger.info(f"  num_workers: {num_workers}")
    logger.info(f"  pin_memory: {pin_memory}")
    logger.info(f"  shuffle: {split == 'train'}")

    # Create DataLoader with configuration parameters
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),  # Only use if we have workers
        drop_last=(split == 'train')  # Drop incomplete batches for training
    )
    
    return dataloader, dataset

def test_distillation_dataset():
    """Test function for distillation dataset"""
    from omegaconf import DictConfig
    
    # Mock configuration
    config = DictConfig({
        'main_data_dir': 'bird_sound_dataset',
        'allowed_bird_classes': None,
        'sample_rate': 32000,
        'clip_duration': 3.0,
        'extract_calls': False,
        'lowcut': 150.0,
        'highcut': 16000.0,
        'augmentation': {'enabled': False},
        'batch_size': 4
    })
    
    try:
        # Test dataset creation
        dataset = DistillationBirdSoundDataset(
            soft_labels_path='soft_labels',
            root_dir=config.main_data_dir,
            allowed_classes=config.allowed_bird_classes,
            sr=config.sample_rate,
            clip_duration=config.clip_duration,
            subset='training'
        )
        
        # Test data loading
        audio, hard_label, soft_labels = dataset[0]
        logger.info(f"Audio shape: {audio.shape}")
        logger.info(f"Hard label: {hard_label}")
        logger.info(f"Soft labels shape: {soft_labels.shape}")
        logger.info(f"Soft labels sum: {soft_labels.sum():.4f}")
        logger.info("Test passed!")
        
    except FileNotFoundError as e:
        logger.info(f"Test skipped (missing files): {e}")
    except Exception as e:
        logger.info(f"Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_distillation_dataset() 
