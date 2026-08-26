#%%
import torch
import os,sys
sys.path.append(os.path.dirname(__file__))
# parent
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
# grandparent
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
import numpy as np
import random
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet.apis import init_detector
import matplotlib.pyplot as plt
from mmengine.registry import DATASETS, METRICS
import torch
from mmdet.models.data_preprocessors import DetDataPreprocessor3D
import time
import torch.cuda as cuda
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def calculate_metrics_with_std(predictions, ground_truths):
    """Calculate regression metrics with standard deviations."""
    mae_values = np.abs(predictions - ground_truths)
    errors = predictions - ground_truths
    
    return {
        'mae_mean': np.mean(mae_values),
        'mae_std': np.std(mae_values),
        'mse': mean_squared_error(ground_truths, predictions),
        'rmse': np.sqrt(mean_squared_error(ground_truths, predictions)),
        'r2': r2_score(ground_truths, predictions),
        'mean_error': np.mean(errors),
        'std_error': np.std(errors),
        'median_abs_error': np.median(mae_values),
    }

# Timer class to measure execution time
class Timer:
    def __init__(self, name):
        self.name = name

        self.start_time = None
        self.end_time = None
        
    def __enter__(self):
        self.start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return self
        
    def __exit__(self, *args):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.end_time = time.time()
        elapsed_time = self.end_time - self.start_time
        print(f"[TIMER] {self.name}: {elapsed_time:.4f} seconds")
        return False

# Function to print GPU utilization info
def print_gpu_info():
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        print(f"\n--- GPU Information ({device_count} devices) ---")
        for i in range(device_count):
            print(f"Device {i}: {torch.cuda.get_device_name(i)}")
            if hasattr(torch.cuda, 'memory_reserved'):
                print(f"  Memory Reserved: {torch.cuda.memory_reserved(i) / 1024**2:.1f} MB")
                print(f"  Memory Allocated: {torch.cuda.memory_allocated(i) / 1024**2:.1f} MB")
            else:
                print(f"  Memory Usage: {torch.cuda.memory_allocated(i) / 1024**2:.1f} MB")
        print("-----------------------------------\n")

# Load configuration
# Update these paths according to your setup
checkpoint_file = '/home/lukas/projects/med_mm_detection_testing/work_dirs/deformable-detr_r50_multitask_artillery_deformable_detr3d_r50_multitask_artillery/best_regression_mae_epoch_780.pth'
config_file = '/home/lukas/projects/med_mm_detection_testing/configs/deformable_detr3d/deformable-detr_r50_multitask_artillery.py'

# Define dataset configuration for regression
dataset_cfg = {
    'type': 'ArtilleryDataset',
    'data_root': '/home/lukas/data/ARTILLERY/',
    'ann_file': 'annotations/artillery_train_6months.json',
    # 'ann_file': 'annotations/artillery_individual_val_6months.json'   ,
    'data_prefix': {'img': 'images', 'binary': ''},
    'filter_cfg': {'require_bmd': True, 'max_time_gap': 6},
    'pipeline': [
        {'type': 'LoadImageFromFile3D', 'imdecode_backend': 'Numpy'},
        {'type': 'PackRegressionInputs',
         'meta_keys': ('img_id', 'img_path', 'ori_shape', 'img_shape',
                       'scale_factor', 'art_id', 'bmd',
                       'regression_target', 'gt_regression_target')}
    ]
}

print_gpu_info()

# Load config and initialize model
print("Loading configuration...")
with Timer("Config loading"):
    cfg = Config.fromfile(config_file)
    # Initialize the default scope
    init_default_scope(cfg.get('default_scope', 'mmdet'))

# Initialize the model
print("Initializing model...")
with Timer("Model initialization"):
    model = init_detector(config_file, checkpoint_file, device='cuda:0')

print('model size: ', sum(p.numel() for p in model.parameters())/1024**2, 'MB')
print('model parameter count: ', sum(p.numel() for p in model.parameters()))

# Build dataset
dataset = DATASETS.build(dataset_cfg)
print(f"Dataset size: {len(dataset)}")

# Initialize data preprocessor
mean = cfg.model.data_preprocessor.get('mean', [-208.4])
std = cfg.model.data_preprocessor.get('std', [387.97])
preprocessor = DetDataPreprocessor3D(mean=mean, std=std)
device = next(model.parameters()).device

# Lists to collect all predictions and ground truths
all_predictions = []
all_ground_truths = []
all_sample_ids = []
all_art_ids = []

print("\n" + "="*60)
print("Processing all samples in the dataset...")
print("="*60)

class_labels = []
# Process all samples
total_samples = len(dataset)
with Timer(f"Processing {total_samples} samples"):
    for sample_idx in range(total_samples):
        if (sample_idx + 1) % 10 == 0 or sample_idx == 0:
            print(f"Processing sample {sample_idx + 1}/{total_samples}...")
        
        try:
            # Get sample from dataset
            sample = dataset[sample_idx]

            print(sample['data_samples'])
            
            # Extract ground truth before preprocessing
            class_labels.append(sample['data_samples'].gt_class_label)

            if 'data_samples' in sample:
                data_instance = sample['data_samples']
                if hasattr(data_instance, 'gt_regression_target'):
                    gt_val = data_instance.gt_regression_target
                    if isinstance(gt_val, torch.Tensor):
                        gt_val = gt_val.cpu().item()
                elif hasattr(data_instance, 'metainfo'):
                    metainfo = data_instance.metainfo
                    if 'gt_regression_target' in metainfo:
                        gt_val = metainfo['gt_regression_target']
                        if isinstance(gt_val, (list, np.ndarray)):
                            gt_val = float(np.array(gt_val).mean())
                    elif 'bmd' in metainfo:
                        gt_val = metainfo['bmd']
                        gt_val = float(gt_val)
                    if 'art_id' in metainfo:
                        art_id = metainfo['art_id']
            
            if gt_val is None:
                print(f"Warning: No ground truth found for sample {sample_idx}, skipping...")
                continue
            
            # Create a copy of the sample for preprocessing
            preprocessed_instance = sample.copy()
            preprocessed_instance['inputs'] = [preprocessed_instance['inputs']]
            preprocessed_instance['data_samples'] = [preprocessed_instance['data_samples']]
            
            # Preprocess data
            preprocessed_data = preprocessor(preprocessed_instance)
            
            # Move inputs to device
            inputs = preprocessed_data['inputs'].to(device)
            data_samples = [preprocessed_data['data_samples'][0].to(device)]
            
            # Run model inference
            with torch.no_grad():
                result = model.predict(inputs, data_samples, rescale=False)
            
            # Extract prediction
            pred_val = None
            if isinstance(result, list) and len(result) > 0:
                res = result[0]
                if hasattr(res, 'pred_instances'):
                    pred_instances = res.pred_instances
                    if hasattr(pred_instances, 'regression_pred'):
                        pred_val = pred_instances.regression_pred
                        if isinstance(pred_val, torch.Tensor):
                            pred_val = pred_val.cpu().item()
            
            if pred_val is not None:
                all_predictions.append(pred_val)
                all_ground_truths.append(gt_val)
                all_sample_ids.append(sample_idx)
                if art_id is not None:
                    all_art_ids.append(art_id)
            
        except Exception as e:
            print(f"Error processing sample {sample_idx}: {e}")
            continue
print(f"\nSuccessfully processed {len(all_predictions)}/{total_samples} samples")
print(class_labels)
#%% number of each class
for label in np.unique(class_labels):
    print(f"Number of samples for class {label}: {np.sum(class_labels == label)}")
    print(f"Percentage of samples for class {label}: {np.sum(class_labels == label) / len(class_labels) * 100:.2f}%")
    print(f"calculated weight for class {label}: {total_samples / (np.sum(class_labels == label) * 3)}")

#%%
# Convert to numpy arrays for easier computation
all_predictions = np.array(all_predictions)
all_ground_truths = np.array(all_ground_truths)

# Calculate overall regression metrics
print("\n" + "="*60)
print("OVERALL REGRESSION STATISTICS")
print("="*60)
if len(all_predictions) > 0:
    print(all_predictions.shape)
    all_ground_truths = all_ground_truths.squeeze()
    
    # Calculate metrics with standard deviations
    metrics = calculate_metrics_with_std(all_predictions, all_ground_truths)
    mae = metrics['mae_mean']
    mae_std = metrics['mae_std']
    mse = metrics['mse']
    rmse = metrics['rmse']
    r2 = metrics['r2']
    mean_error = metrics['mean_error']
    std_error = metrics['std_error']
    median_abs_error = metrics['median_abs_error']
    
    # Additional statistics
    errors = all_predictions - all_ground_truths
    abs_errors = np.abs(errors)
    
    # Percentage errors (if ground truth is not zero)
    pct_errors = []
    for i in range(len(all_ground_truths)):
        if all_ground_truths[i] != 0:
            pct_errors.append(abs(errors[i]) / abs(all_ground_truths[i]) * 100)
    mean_pct_error = np.mean(pct_errors) if len(pct_errors) > 0 else None
    std_pct_error = np.std(pct_errors) if len(pct_errors) > 0 else None
    
    print(f"\n--- Regression Metrics ---")
    print(f"Number of samples: {len(all_predictions)}")
    print(f"MAE (Mean Absolute Error): {mae:.4f} ± {mae_std:.4f}")
    print(f"MSE (Mean Squared Error): {mse:.4f}")
    print(f"RMSE (Root Mean Squared Error): {rmse:.4f}")
    print(f"R² (Coefficient of Determination): {r2:.4f}")
    print(f"\n--- Error Statistics ---")
    print(f"Mean Error (bias): {mean_error:.4f} ± {std_error:.4f}")
    print(f"Median Absolute Error: {median_abs_error:.4f}")
    if mean_pct_error is not None:
        print(f"Mean Percentage Error: {mean_pct_error:.2f}% ± {std_pct_error:.2f}%")
    
    print(f"\n--- Value Ranges ---")
    print(f"Ground Truth - Min: {all_ground_truths.min():.4f}, Max: {all_ground_truths.max():.4f}, Mean: {all_ground_truths.mean():.4f} ± {all_ground_truths.std():.4f}")
    print(f"Predictions - Min: {all_predictions.min():.4f}, Max: {all_predictions.max():.4f}, Mean: {all_predictions.mean():.4f} ± {all_predictions.std():.4f}")
    
    # Per-class regression metrics
    print(f"\n" + "="*60)
    print("PER-CLASS REGRESSION STATISTICS")
    print("="*60)
    class_labels = np.array(class_labels)
    unique_classes = np.unique(class_labels)
    
    for cls in unique_classes:
        mask = class_labels == cls
        if np.sum(mask) > 0:
            cls_preds = all_predictions[mask]
            cls_gts = all_ground_truths[mask]
            cls_metrics = calculate_metrics_with_std(cls_preds, cls_gts)
            
            print(f"\n--- Class {cls} (n={np.sum(mask)}) ---")
            print(f"MAE: {cls_metrics['mae_mean']:.4f} ± {cls_metrics['mae_std']:.4f}")
            print(f"RMSE: {cls_metrics['rmse']:.4f}")
            print(f"R²: {cls_metrics['r2']:.4f}")
            print(f"Mean Error: {cls_metrics['mean_error']:.4f} ± {cls_metrics['std_error']:.4f}")
            print(f"GT Range: [{cls_gts.min():.4f}, {cls_gts.max():.4f}], Mean: {cls_gts.mean():.4f} ± {cls_gts.std():.4f}")
            print(f"Pred Range: [{cls_preds.min():.4f}, {cls_preds.max():.4f}], Mean: {cls_preds.mean():.4f} ± {cls_preds.std():.4f}")
    

    # Visualizations
    print("\nGenerating visualizations...")

    # 1. Scatter plot: Prediction vs Ground Truth
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # Scatter plot
    ax = axes[0, 0]

    ax.scatter(all_ground_truths, all_predictions, alpha=0.6, s=50)
    min_val = min(all_ground_truths.min(), all_predictions.min())
    max_val = max(all_ground_truths.max(), all_predictions.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction', linewidth=2)
    ax.set_xlabel('Ground Truth', fontsize=12)
    ax.set_ylabel('Prediction', fontsize=12)
    ax.set_title('Prediction vs Ground Truth', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    # Add metrics text
    textstr = f'MAE: {mae:.4f}\nRMSE: {rmse:.4f}\nR²: {r2:.4f}'
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    # Error distribution
    ax = axes[0, 1]
    ax.hist(errors, bins=30,  alpha=0.7)
    ax.set_xlabel('Error (Prediction - Ground Truth)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Error Distribution', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Absolute error distribution
    ax = axes[1, 0]
    ax.hist(abs_errors, bins=30, alpha=0.7)
    ax.set_xlabel('Absolute Error', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Absolute Error Distribution', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Residual plot
    ax = axes[1, 1]
    ax.scatter(all_ground_truths, errors, alpha=0.6, s=50)
    ax.set_xlabel('Ground Truth', fontsize=12)
    ax.set_ylabel('Residual (Prediction - Ground Truth)', fontsize=12)
    ax.set_title('Residual Plot', fontsize=14)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('regression_analysis.png', dpi=150, bbox_inches='tight')
    print("Saved visualization to 'regression_analysis.png'")
    plt.show()

    # 2. Additional detailed plots
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Prediction vs Ground Truth with density
    ax = axes[0]
    scatter = ax.scatter(all_ground_truths, all_predictions, c=abs_errors, 
                        cmap='viridis', alpha=0.6, s=50)
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', 
            label='Perfect Prediction', linewidth=2)
    ax.set_xlabel('Ground Truth', fontsize=12)
    ax.set_ylabel('Prediction', fontsize=12)
    ax.set_title('Prediction vs Ground Truth (colored by absolute error)', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax, label='Absolute Error')

    # Box plot of errors
    ax = axes[1]
    bp = ax.boxplot([errors], labels=['Error'], patch_artist=True)
    bp['boxes'][0].set_facecolor('lightblue')

    ax.set_ylabel('Error (Prediction - Ground Truth)', fontsize=12)
    ax.set_title('Error Distribution (Box Plot)', fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('regression_analysis_detailed.png', dpi=150, bbox_inches='tight')
    print("Saved detailed visualization to 'regression_analysis_detailed.png'")
    plt.show()
else:
    print("No predictions were generated. Cannot compute statistics or visualizations.")

print("\n" + "="*60)
print("Analysis complete!")
print("="*60)

# number of samples per class


