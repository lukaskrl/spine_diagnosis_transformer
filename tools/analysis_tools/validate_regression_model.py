"""
Validation script for regression model evaluation.
Computes comprehensive statistics for regression and classification performance.

Usage:
    python tools/analysis_tools/validate_regression_model.py
"""
#%%

import torch
import os
import sys
import numpy as np

import matplotlib.pyplot as plt
from pathlib import Path
import time
import pandas as pd

# Add project paths
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet.apis import init_detector
from mmengine.registry import DATASETS
from mmdet.models.data_preprocessors import DetDataPreprocessor3D
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report, balanced_accuracy_score,
    cohen_kappa_score
)
from scipy.stats import pearsonr, spearmanr


class Timer:
    """Context manager for timing code blocks."""
    def __init__(self, name):
        self.name = name
        self.start_time = None
        
    def __enter__(self):
        self.start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return self
        
    def __exit__(self, *args):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.time() - self.start_time
        print(f"[TIMER] {self.name}: {elapsed:.4f} seconds")
        return False


def print_gpu_info():
    """Print GPU memory information."""
    if torch.cuda.is_available():
        print(f"\n--- GPU Information ({torch.cuda.device_count()} devices) ---")
        for i in range(torch.cuda.device_count()):
            print(f"Device {i}: {torch.cuda.get_device_name(i)}")
            print(f"  Memory Reserved: {torch.cuda.memory_reserved(i) / 1024**2:.1f} MB")
            print(f"  Memory Allocated: {torch.cuda.memory_allocated(i) / 1024**2:.1f} MB")
        print("-----------------------------------\n")


def detect_outliers(errors, method='iqr', threshold=1.5):
    """
    Detect outliers in prediction errors.
    
    Args:
        errors: Array of prediction errors
        method: 'iqr' (Interquartile Range) or 'zscore' (Z-score)
        threshold: For IQR method, multiplier (default 1.5 = mild outlier, 3.0 = extreme)
                   For zscore method, number of standard deviations
    
    Returns:
        outlier_mask: Boolean array indicating outliers
        outlier_info: Dict with outlier detection parameters
    """
    abs_errors = np.abs(errors)
    
    if method == 'iqr':
        q1 = np.percentile(abs_errors, 25)
        q3 = np.percentile(abs_errors, 75)
        iqr = q3 - q1
        upper_bound = q3 + threshold * iqr
        outlier_mask = abs_errors > upper_bound
        outlier_info = {
            'method': 'IQR',
            'q1': q1,
            'q3': q3,
            'iqr': iqr,
            'threshold_multiplier': threshold,
            'upper_bound': upper_bound
        }
    elif method == 'zscore':
        mean_err = np.mean(abs_errors)
        std_err = np.std(abs_errors)
        z_scores = (abs_errors - mean_err) / std_err
        outlier_mask = z_scores > threshold
        outlier_info = {
            'method': 'Z-score',
            'mean': mean_err,
            'std': std_err,
            'threshold': threshold
        }
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return outlier_mask, outlier_info


def compute_regression_metrics(ground_truths, predictions):
    """Compute comprehensive regression metrics."""
    gt = np.array(ground_truths)
    pred = np.array(predictions)
    
    mae = mean_absolute_error(gt, pred)
    mse = mean_squared_error(gt, pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(gt, pred)
    
    errors = pred - gt
    abs_errors = np.abs(errors)
    squared_errors = errors ** 2
    
    mean_error = np.mean(errors)  # Bias
    std_error = np.std(errors)
    std_mae = np.std(abs_errors)
    std_rmse = np.std(squared_errors)
    
    median_ae = np.median(abs_errors)
    max_ae = np.max(abs_errors)
    
    # Detect outliers
    outlier_mask, outlier_info = detect_outliers(errors, method='iqr', threshold=1.5)
    
    # Percentage errors (avoid division by zero)
    valid_mask = gt != 0
    if valid_mask.sum() > 0:
        mape = np.mean(np.abs(errors[valid_mask] / gt[valid_mask])) * 100
    else:
        mape = np.nan
    
    # Correlations
    pearson_r, pearson_p = pearsonr(gt, pred)
    spearman_r, spearman_p = spearmanr(gt, pred)
    
    # Ground truth and prediction statistics
    gt_mean = np.mean(gt)
    gt_std = np.std(gt)
    pred_mean = np.mean(pred)
    pred_std = np.std(pred)
    
    return {
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'r2': r2,
        'pearson_r': pearson_r,
        'pearson_p': pearson_p,
        'spearman_r': spearman_r,
        'spearman_p': spearman_p,
        'mean_error': mean_error,
        'std_error': std_error,
        'std_mae': std_mae,
        'std_rmse': std_rmse,
        'median_ae': median_ae,
        'max_ae': max_ae,
        'mape': mape,
        'gt_mean': gt_mean,
        'gt_std': gt_std,
        'pred_mean': pred_mean,
        'pred_std': pred_std,
        'errors': errors,
        'ground_truths': gt,
        'predictions': pred,
        'outlier_mask': outlier_mask,
        'outlier_info': outlier_info
    }


def compute_classification_metrics(gt_labels, pred_labels, class_names=None):
    """Compute classification metrics."""
    gt = np.array(gt_labels)
    pred = np.array(pred_labels)
    
    accuracy = accuracy_score(gt, pred)
    balanced_acc = balanced_accuracy_score(gt, pred)
    weighted_kappa = cohen_kappa_score(gt, pred, weights='quadratic')
    
    precision, recall, f1, support = precision_recall_fscore_support(
        gt, pred, average=None, zero_division=0
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        gt, pred, average='macro', zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        gt, pred, average='weighted', zero_division=0
    )
    
    cm = confusion_matrix(gt, pred)
    
    return {
        'accuracy': accuracy,
        'balanced_accuracy': balanced_acc,
        'weighted_kappa': weighted_kappa,
        'precision_per_class': precision,
        'recall_per_class': recall,
        'f1_per_class': f1,
        'support_per_class': support,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted,
        'confusion_matrix': cm
    }


def print_regression_report(metrics, ages=None):
    """Print formatted regression metrics report.

    Ground truth and prediction statistics are computed for subjects age >= 50
    when ages are provided.
    """
    print("\n" + "="*60)
    print("REGRESSION PERFORMANCE METRICS")
    print("="*60)
    
    print(f"\n--- Basic Metrics ---")
    print(f"Mean Absolute Error (MAE):     {metrics['mae']:.4f}  (Std: {metrics['std_mae']:.4f})")
    print(f"Mean Squared Error (MSE):      {metrics['mse']:.4f}")
    print(f"Root Mean Squared Error (RMSE):{metrics['rmse']:.4f}  (Std: {metrics['std_rmse']:.4f})")
    print(f"R² Score:                      {metrics['r2']:.4f}")
    
    print(f"\n--- Correlation Analysis ---")
    print(f"Pearson Correlation (r):       {metrics['pearson_r']:.4f}  (p-value: {metrics['pearson_p']:.2e})")
    print(f"Spearman Correlation (ρ):      {metrics['spearman_r']:.4f}  (p-value: {metrics['spearman_p']:.2e})")
    
    print(f"\n--- Error Distribution ---")
    print(f"Mean Error (Bias):             {metrics['mean_error']:.4f}")
    print(f"Std of Error:                  {metrics['std_error']:.4f}")
    print(f"Median Absolute Error:         {metrics['median_ae']:.4f}")
    print(f"Max Absolute Error:            {metrics['max_ae']:.4f}")
    print(f"MAPE:                          {metrics['mape']:.2f}%")
    
    print(f"\n--- Error Percentiles ---")
    errors = np.abs(metrics['errors'])
    for p in [50, 75, 90, 95, 99]:
        val = np.percentile(errors, p)
        print(f"  {p}th percentile:              {val:.4f}")
    
    # Outlier information
    outlier_mask = metrics['outlier_mask']
    outlier_info = metrics['outlier_info']
    num_outliers = outlier_mask.sum()
    
    print(f"\n--- Outlier Detection ({outlier_info['method']} method) ---")
    print(f"  Outlier threshold (abs error): {outlier_info['upper_bound']:.4f}")
    print(f"  Q1: {outlier_info['q1']:.4f}, Q3: {outlier_info['q3']:.4f}, IQR: {outlier_info['iqr']:.4f}")
    print(f"  Number of outliers:            {num_outliers} ({100*num_outliers/len(outlier_mask):.1f}%)")
    
    gt = metrics['ground_truths']
    pred = metrics['predictions']

    gt_stats = gt
    pred_stats = pred
    stats_label = "(all ages)"

    if ages is not None and len(ages) == len(gt):
        ages_arr = np.array(ages)
        valid_mask = ~np.array([a is None for a in ages_arr])
        if valid_mask.sum() > 0:
            ages_valid = ages_arr[valid_mask].astype(float)
            age_mask = ages_valid >= 50
            if age_mask.sum() > 0:
                gt_stats = gt[valid_mask][age_mask]
                pred_stats = pred[valid_mask][age_mask]
                stats_label = "(age >= 50)"
            else:
                print("\nWarning: No subjects age >= 50 for ground truth statistics.")

    print(f"\n--- Ground Truth Statistics {stats_label} ---")
    print(f"  Min:    {gt_stats.min():.4f}")
    print(f"  Max:    {gt_stats.max():.4f}")
    print(f"  Mean:   {metrics['gt_mean']:.4f}")
    print(f"  Std:    {metrics['gt_std']:.4f}")

    print(f"\n--- Prediction Statistics {stats_label} ---")
    print(f"  Min:    {pred_stats.min():.4f}")
    print(f"  Max:    {pred_stats.max():.4f}")
    print(f"  Mean:   {metrics['pred_mean']:.4f}")
    print(f"  Std:    {metrics['pred_std']:.4f}")


def print_classification_report(metrics, class_names=None):
    """Print formatted classification metrics report."""
    print("\n" + "="*60)
    print("CLASSIFICATION PERFORMANCE METRICS")
    print("="*60)
    
    if class_names is None:
        num_classes = len(metrics['precision_per_class'])
        class_names = [f'Class {i}' for i in range(num_classes)]
    
    print(f"\n--- Overall Metrics ---")
    print(f"Accuracy:                      {metrics['accuracy']:.4f}")
    print(f"Balanced Accuracy:             {metrics['balanced_accuracy']:.4f}")
    print(f"Weighted Kappa (Quadratic):    {metrics['weighted_kappa']:.4f}")
    print(f"Macro Precision:               {metrics['precision_macro']:.4f}")
    print(f"Macro Recall:                  {metrics['recall_macro']:.4f}")
    print(f"Macro F1-Score:                {metrics['f1_macro']:.4f}")
    print(f"Weighted F1-Score:             {metrics['f1_weighted']:.4f}")
    
    print(f"\n--- Per-Class Metrics ---")
    print(f"{'Class':<20} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print("-" * 60)
    for i, name in enumerate(class_names):
        print(f"{name:<20} {metrics['precision_per_class'][i]:>10.4f} "
              f"{metrics['recall_per_class'][i]:>10.4f} "
              f"{metrics['f1_per_class'][i]:>10.4f} "
              f"{int(metrics['support_per_class'][i]):>10}")
    
    print(f"\n--- Confusion Matrix ---")
    cm = metrics['confusion_matrix']
    print(f"{'':>15}", end="")
    for name in class_names:
        print(f"{name:>12}", end="")
    print()
    for i, name in enumerate(class_names):
        print(f"{name:>15}", end="")
        for j in range(len(class_names)):
            print(f"{cm[i, j]:>12}", end="")
        print()


def plot_regression_results(metrics, save_path=None):
    """Create visualization plots for regression results."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    gt = metrics['ground_truths']
    pred = metrics['predictions']
    errors = metrics['errors']
    
    # Get outlier mask
    outlier_mask = metrics.get('outlier_mask', np.zeros(len(gt), dtype=bool))
    normal_mask = ~outlier_mask
    
    # Scatter plot: predictions vs ground truth (with outliers highlighted)
    ax1 = axes[0, 0]
    ax1.scatter(gt[normal_mask], pred[normal_mask], alpha=0.5, s=20, c='blue', label='Normal')
    if outlier_mask.any():
        ax1.scatter(gt[outlier_mask], pred[outlier_mask], alpha=0.8, s=50, c='red', 
                    marker='x', linewidths=2, label=f'Outliers ({outlier_mask.sum()})')
    min_val = min(gt.min(), pred.min())
    max_val = max(gt.max(), pred.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'k--', label='Perfect prediction')
    ax1.set_xlabel('Ground Truth BMD')
    ax1.set_ylabel('Predicted BMD')
    ax1.set_title(f'Predictions vs Ground Truth (R²={metrics["r2"]:.4f})')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Error histogram
    ax2 = axes[0, 1]
    ax2.hist(errors, bins=50, edgecolor='black', alpha=0.7)
    ax2.axvline(x=0, color='r', linestyle='--', label='Zero error')
    ax2.axvline(x=metrics['mean_error'], color='g', linestyle='--', 
                label=f'Mean error: {metrics["mean_error"]:.4f}')
    ax2.set_xlabel('Prediction Error')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Error Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Residuals plot (with outliers highlighted)
    ax3 = axes[1, 0]
    ax3.scatter(gt[normal_mask], errors[normal_mask], alpha=0.5, s=20, c='blue', label='Normal')
    if outlier_mask.any():
        ax3.scatter(gt[outlier_mask], errors[outlier_mask], alpha=0.8, s=50, c='red',
                    marker='x', linewidths=2, label=f'Outliers ({outlier_mask.sum()})')
    ax3.axhline(y=0, color='k', linestyle='--')
    # Add outlier threshold lines
    if 'outlier_info' in metrics:
        threshold = metrics['outlier_info']['upper_bound']
        ax3.axhline(y=threshold, color='orange', linestyle=':', alpha=0.7, label=f'Outlier threshold (±{threshold:.3f})')
        ax3.axhline(y=-threshold, color='orange', linestyle=':', alpha=0.7)
    ax3.set_xlabel('Ground Truth BMD')
    ax3.set_ylabel('Residual (Pred - GT)')
    ax3.set_title('Residuals vs Ground Truth')
    ax3.legend(loc='upper right', fontsize=8)
    ax3.grid(True, alpha=0.3)
    
    # Absolute error histogram
    ax4 = axes[1, 1]
    abs_errors = np.abs(errors)
    ax4.hist(abs_errors, bins=50, edgecolor='black', alpha=0.7)
    ax4.axvline(x=metrics['mae'], color='r', linestyle='--', 
                label=f'MAE: {metrics["mae"]:.4f}')
    ax4.axvline(x=metrics['median_ae'], color='g', linestyle='--', 
                label=f'Median AE: {metrics["median_ae"]:.4f}')
    ax4.set_xlabel('Absolute Error')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Absolute Error Distribution')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nPlot saved to: {save_path}")
    
    plt.show()


def plot_classification_results(metrics, class_names=None, save_path=None):
    """Create visualization plots for classification results."""
    if class_names is None:
        num_classes = len(metrics['precision_per_class'])
        class_names = [f'Class {i}' for i in range(num_classes)]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Confusion matrix heatmap
    ax1 = axes[0]
    cm = metrics['confusion_matrix']
    im = ax1.imshow(cm, interpolation='nearest', cmap='Blues')
    ax1.figure.colorbar(im, ax=ax1)
    ax1.set(xticks=np.arange(cm.shape[1]),
            yticks=np.arange(cm.shape[0]),
            xticklabels=class_names,
            yticklabels=class_names,
            ylabel='True label',
            xlabel='Predicted label',
            title='Confusion Matrix')
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax1.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    # Per-class metrics bar chart
    ax2 = axes[1]
    x = np.arange(len(class_names))
    width = 0.25
    
    ax2.bar(x - width, metrics['precision_per_class'], width, label='Precision')
    ax2.bar(x, metrics['recall_per_class'], width, label='Recall')
    ax2.bar(x + width, metrics['f1_per_class'], width, label='F1-Score')
    
    ax2.set_xlabel('Class')
    ax2.set_ylabel('Score')
    ax2.set_title('Per-Class Classification Metrics')
    ax2.set_xticks(x)
    ax2.set_xticklabels(class_names)
    ax2.legend()
    ax2.set_ylim(0, 1.1)
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nPlot saved to: {save_path}")
    
    plt.show()


def plot_bmd_by_classification(ground_truths, predictions, class_labels_gt, class_names, 
                                outlier_mask=None, save_path=None):
    """Create BMD scatter plot color-coded by classification."""
    gt = np.array(ground_truths)
    pred = np.array(predictions)
    classes = np.array(class_labels_gt)
    
    # Define colors for each class
    colors = ['#e74c3c', '#f39c12', '#27ae60']  # Red, Orange, Green for Osteoporosis, Osteopenia, Normal
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Ground Truth BMD by class
    ax1 = axes[0]
    for i, (name, color) in enumerate(zip(class_names, colors)):
        mask = classes == i
        ax1.scatter(np.arange(mask.sum()), gt[mask], c=color, alpha=0.7, s=30, label=f'{name} (n={mask.sum()})')
    ax1.set_xlabel('Sample Index (within class)')
    ax1.set_ylabel('Ground Truth BMD')
    ax1.set_title('Ground Truth BMD Distribution by Classification')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Predictions vs Ground Truth color-coded by class
    ax2 = axes[1]
    for i, (name, color) in enumerate(zip(class_names, colors)):
        mask = classes == i
        ax2.scatter(gt[mask], pred[mask], c=color, alpha=0.6, s=30, label=f'{name} (n={mask.sum()})')
    
    # Highlight outliers if provided
    if outlier_mask is not None and outlier_mask.any():
        ax2.scatter(gt[outlier_mask], pred[outlier_mask], facecolors='none', edgecolors='black',
                    s=100, linewidths=2, label=f'Outliers ({outlier_mask.sum()})')
    
    min_val = min(gt.min(), pred.min())
    max_val = max(gt.max(), pred.max())
    ax2.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, label='Perfect prediction')
    ax2.set_xlabel('Ground Truth BMD')
    ax2.set_ylabel('Predicted BMD')
    ax2.set_title('Predictions vs Ground Truth (Color-coded by Class)')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    plt.show()


def plot_age_analysis(ages, ground_truths, predictions, errors, class_labels_gt=None, 
                      class_names=None, save_path=None):
    """Create age distribution and error by age analysis plots."""
    ages = np.array(ages)
    gt = np.array(ground_truths)
    pred = np.array(predictions)
    errors = np.array(errors)
    abs_errors = np.abs(errors)
    
    # Filter out None ages and keep only age >= 50
    valid_mask = ~np.array([a is None for a in ages])
    if valid_mask.sum() == 0:
        print("Warning: No valid age data available for age analysis plots.")
        return
    
    ages_valid = ages[valid_mask].astype(float)
    age_mask = ages_valid >= 50
    if age_mask.sum() == 0:
        print("Warning: No subjects age >= 50 for age analysis plots.")
        return
    
    ages_valid = ages_valid[age_mask]
    gt_valid = gt[valid_mask][age_mask]
    pred_valid = pred[valid_mask][age_mask]
    errors_valid = errors[valid_mask][age_mask]
    abs_errors_valid = abs_errors[valid_mask][age_mask]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Age Distribution Histogram
    ax1 = axes[0, 0]
    ax1.hist(ages_valid, bins=20, edgecolor='black', alpha=0.7, color='steelblue')
    ax1.axvline(x=np.mean(ages_valid), color='red', linestyle='--', 
                label=f'Mean: {np.mean(ages_valid):.1f}')
    ax1.axvline(x=np.median(ages_valid), color='green', linestyle='--', 
                label=f'Median: {np.median(ages_valid):.1f}')
    ax1.set_xlabel('Age')
    ax1.set_ylabel('Frequency')
    ax1.set_title(f'Age Distribution (n={len(ages_valid)})')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Absolute Error vs Age (scatter with trend line)
    ax2 = axes[0, 1]
    ax2.scatter(ages_valid, abs_errors_valid, alpha=0.5, s=30, c='steelblue')
    
    # Add trend line
    z = np.polyfit(ages_valid, abs_errors_valid, 1)
    p = np.poly1d(z)
    age_range = np.linspace(ages_valid.min(), ages_valid.max(), 100)
    ax2.plot(age_range, p(age_range), 'r--', linewidth=2, 
             label=f'Trend (slope={z[0]:.4f})')
    
    # Correlation
    corr = np.corrcoef(ages_valid, abs_errors_valid)[0, 1]
    ax2.set_xlabel('Age')
    ax2.set_ylabel('Absolute Error')
    ax2.set_title(f'Absolute Error vs Age (r={corr:.3f})')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Boxplot of errors by age groups
    ax3 = axes[1, 0]
    age_bins = [50, 60, 70, 80, 100]
    age_labels = ['50-60', '60-70', '70-80', '80+']
    age_groups = pd.cut(ages_valid, bins=age_bins, labels=age_labels)
    
    # Create data for boxplot
    boxplot_data = []
    boxplot_labels = []
    for label in age_labels:
        mask = age_groups == label
        if mask.sum() > 0:
            boxplot_data.append(abs_errors_valid[mask])
            boxplot_labels.append(f'{label}\n(n={mask.sum()})')
    
    bp = ax3.boxplot(boxplot_data, tick_labels=boxplot_labels, patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('lightsteelblue')
    ax3.set_xlabel('Age Group')
    ax3.set_ylabel('Absolute Error')
    ax3.set_title('Error Distribution by Age Group')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Plot 4: BMD by age with class colors (if available)
    ax4 = axes[1, 1]
    if class_labels_gt is not None and class_names is not None:
        classes_valid = np.array(class_labels_gt)[valid_mask][age_mask]
        colors = ['#e74c3c', '#f39c12', '#27ae60']  # Red, Orange, Green
        for i, (name, color) in enumerate(zip(class_names, colors)):
            mask = classes_valid == i
            if mask.sum() > 0:
                ax4.scatter(ages_valid[mask], gt_valid[mask], c=color, alpha=0.6, 
                           s=30, label=f'{name}')
        ax4.legend()
    else:
        ax4.scatter(ages_valid, gt_valid, alpha=0.5, s=30, c='steelblue')
    
    # Add trend line for BMD vs age
    z_bmd = np.polyfit(ages_valid, gt_valid, 1)
    p_bmd = np.poly1d(z_bmd)
    ax4.plot(age_range, p_bmd(age_range), 'k--', linewidth=2, alpha=0.7)
    
    corr_bmd = np.corrcoef(ages_valid, gt_valid)[0, 1]
    ax4.set_xlabel('Age')
    ax4.set_ylabel('Ground Truth BMD')
    ax4.set_title(f'BMD vs Age (r={corr_bmd:.3f})')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    plt.show()


def plot_bmd_tscore_relationship(ground_truths, t_scores, predictions=None, 
                                  class_labels_gt=None, class_names=None, save_path=None,
                                  ages=None):
    """Analyze and plot the relationship between BMD and T-score (age >= 50 only)."""
    gt = np.array(ground_truths)
    t_scores_arr = np.array(t_scores)
    
    # Filter out None values
    valid_mask = ~np.array([t is None for t in t_scores_arr])
    if valid_mask.sum() == 0:
        print("Warning: No valid T-score data available for BMD-T-score analysis.")
        return None
    
    # Filter by age >= 50 if ages provided
    if ages is not None and len(ages) == len(t_scores_arr):
        ages_arr = np.array(ages)
        age_valid_mask = ~np.array([a is None for a in ages_arr])
        if age_valid_mask.sum() == 0:
            print("Warning: No valid age data available for BMD-T-score analysis.")
            return None
        ages_valid = ages_arr[age_valid_mask].astype(float)
        age_mask = ages_valid >= 50
        if age_mask.sum() == 0:
            print("Warning: No subjects age >= 50 for BMD-T-score analysis.")
            return None
        valid_mask = valid_mask & age_valid_mask
        valid_mask = valid_mask & (ages_arr.astype(float) >= 50)
    
    gt_valid = gt[valid_mask]
    t_scores_valid = t_scores_arr[valid_mask].astype(float)
    
    # Calculate correlations
    pearson_r, pearson_p = pearsonr(gt_valid, t_scores_valid)
    spearman_r, spearman_p = spearmanr(gt_valid, t_scores_valid)
    
    print("\n" + "="*60)
    print("BMD vs T-SCORE RELATIONSHIP ANALYSIS")
    print("="*60)
    print(f"Number of samples with valid T-scores (age >= 50): {valid_mask.sum()}")
    print(f"\n--- Correlation Analysis ---")
    print(f"Pearson Correlation (r):       {pearson_r:.4f}  (p-value: {pearson_p:.2e})")
    print(f"Spearman Correlation (ρ):      {spearman_r:.4f}  (p-value: {spearman_p:.2e})")
    
    # Linear regression
    z = np.polyfit(gt_valid, t_scores_valid, 1)
    p = np.poly1d(z)
    print(f"\n--- Linear Regression: T-score = a*BMD + b ---")
    print(f"Slope (a):                     {z[0]:.4f}")
    print(f"Intercept (b):                 {z[1]:.4f}")
    
    # T-score statistics
    print(f"\n--- T-score Statistics ---")
    print(f"  Min:    {t_scores_valid.min():.4f}")
    print(f"  Max:    {t_scores_valid.max():.4f}")
    print(f"  Mean:   {t_scores_valid.mean():.4f}")
    print(f"  Std:    {t_scores_valid.std():.4f}")
    
    # Create plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Define colors for classes
    colors = ['#e74c3c', '#f39c12', '#27ae60']  # Red, Orange, Green
    
    # Plot 1: BMD vs T-score scatter with regression line
    ax1 = axes[0, 0]
    if class_labels_gt is not None and class_names is not None:
        classes_valid = np.array(class_labels_gt)[valid_mask]
        for i, (name, color) in enumerate(zip(class_names, colors)):
            mask = classes_valid == i
            if mask.sum() > 0:
                ax1.scatter(gt_valid[mask], t_scores_valid[mask], c=color, alpha=0.6, 
                           s=30, label=f'{name}')
        ax1.legend()
    else:
        ax1.scatter(gt_valid, t_scores_valid, alpha=0.5, s=30, c='steelblue')
    
    # Regression line
    bmd_range = np.linspace(gt_valid.min(), gt_valid.max(), 100)
    ax1.plot(bmd_range, p(bmd_range), 'k--', linewidth=2, 
             label=f'Fit: T={z[0]:.2f}*BMD{z[1]:+.2f}')
    ax1.axhline(y=-1.0, color='orange', linestyle=':', alpha=0.7, label='Osteopenia threshold (-1.0)')
    ax1.axhline(y=-2.5, color='red', linestyle=':', alpha=0.7, label='Osteoporosis threshold (-2.5)')
    ax1.set_xlabel('Ground Truth BMD')
    ax1.set_ylabel('T-score')
    ax1.set_title(f'BMD vs T-score (Pearson r={pearson_r:.3f})')
    ax1.legend(loc='lower right', fontsize=8)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: T-score distribution histogram
    ax2 = axes[0, 1]
    ax2.hist(t_scores_valid, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    ax2.axvline(x=-1.0, color='orange', linestyle='--', linewidth=2, label='Osteopenia (-1.0)')
    ax2.axvline(x=-2.5, color='red', linestyle='--', linewidth=2, label='Osteoporosis (-2.5)')
    ax2.axvline(x=np.mean(t_scores_valid), color='green', linestyle='--', 
                label=f'Mean: {np.mean(t_scores_valid):.2f}')
    ax2.set_xlabel('T-score')
    ax2.set_ylabel('Frequency')
    ax2.set_title('T-score Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Residuals from linear fit
    ax3 = axes[1, 0]
    residuals = t_scores_valid - p(gt_valid)
    ax3.scatter(gt_valid, residuals, alpha=0.5, s=30, c='steelblue')
    ax3.axhline(y=0, color='r', linestyle='--')
    ax3.set_xlabel('Ground Truth BMD')
    ax3.set_ylabel('Residual (Actual T-score - Predicted)')
    ax3.set_title(f'Residuals of Linear Fit (std={residuals.std():.3f})')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Predictions vs T-score (if predictions available)
    ax4 = axes[1, 1]
    if predictions is not None:
        pred_valid = np.array(predictions)[valid_mask]
        pred_pearson, pred_p = pearsonr(pred_valid, t_scores_valid)
        
        if class_labels_gt is not None and class_names is not None:
            for i, (name, color) in enumerate(zip(class_names, colors)):
                mask = classes_valid == i
                if mask.sum() > 0:
                    ax4.scatter(pred_valid[mask], t_scores_valid[mask], c=color, alpha=0.6, 
                               s=30, label=f'{name}')
            ax4.legend()
        else:
            ax4.scatter(pred_valid, t_scores_valid, alpha=0.5, s=30, c='steelblue')
        
        ax4.axhline(y=-1.0, color='orange', linestyle=':', alpha=0.7)
        ax4.axhline(y=-2.5, color='red', linestyle=':', alpha=0.7)
        ax4.set_xlabel('Predicted BMD')
        ax4.set_ylabel('T-score')
        ax4.set_title(f'Predicted BMD vs T-score (r={pred_pearson:.3f})')
        ax4.grid(True, alpha=0.3)
    else:
        # BMD boxplot by T-score category
        t_categories = []
        for t in t_scores_valid:
            if t <= -2.5:
                t_categories.append('Osteoporosis\n(T≤-2.5)')
            elif t <= -1.0:
                t_categories.append('Osteopenia\n(-2.5<T≤-1.0)')
            else:
                t_categories.append('Normal\n(T>-1.0)')
        
        category_order = ['Osteoporosis\n(T≤-2.5)', 'Osteopenia\n(-2.5<T≤-1.0)', 'Normal\n(T>-1.0)']
        boxplot_data = []
        boxplot_labels = []
        for cat in category_order:
            mask = np.array(t_categories) == cat
            if mask.sum() > 0:
                boxplot_data.append(gt_valid[mask])
                boxplot_labels.append(f'{cat}\n(n={mask.sum()})')
        
        bp = ax4.boxplot(boxplot_data, labels=boxplot_labels, patch_artist=True)
        box_colors = ['#e74c3c', '#f39c12', '#27ae60']
        for patch, color in zip(bp['boxes'], box_colors[:len(bp['boxes'])]):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax4.set_ylabel('Ground Truth BMD')
        ax4.set_title('BMD Distribution by T-score Category')
        ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nPlot saved to: {save_path}")
    
    plt.show()
    
    return {
        'pearson_r': pearson_r,
        'pearson_p': pearson_p,
        'spearman_r': spearman_r,
        'spearman_p': spearman_p,
        'slope': z[0],
        'intercept': z[1]
    }


def main():
    # =====================================================================
    # CONFIGURATION - Update these paths as needed
    # =====================================================================
    base_dir = '/home/lukas/projects/med_mm_detection_testing/work_dirs/deformable-detr_r50_multitask_artillery_no_augmentations_128'
    # find checkpoint that starts with best_regression_mae_epoch_ and ends with .pth in the base_dir
    checkpoint_file = None
    for file in os.listdir(base_dir):
        if file.startswith('best_regression_mae_epoch_') and file.endswith('.pth'):
            checkpoint_file = os.path.join(base_dir, file)
            break
    
    config_file = '/home/lukas/projects/med_mm_detection_testing/configs/deformable_detr3d/deformable-detr_r50_multitask_artillery.py'
    
    # Available annotation files:
    #   - artillery_val_128x128x128_balanced.json (validation set)
    #   - artillery_train_128x128x128_balanced.json (training set)
    #   - artillery_all_128x128x128_balanced.json (all data)
    # NOTE: artillery_train_6months.json is EMPTY!
    
    dataset_cfg = {
        'type': 'ArtilleryDataset',
        'data_root': '/home/lukas/data/ARTILLERY/',
        'ann_file': 'annotations/artillery_val_128x128x128_balanced.json',
        'data_prefix': {'img': 'images', 'binary': ''},
        'filter_cfg': None,  # Disable filtering to include all samples
        'test_mode': True,   # Important for validation
        'pipeline': [
            {'type': 'LoadImageFromFile3D', 'imdecode_backend': 'Numpy'},
            {'type': 'PackRegressionInputs',
             # Note: gt_class_label is set as a data field, NOT metainfo
             'meta_keys': ('img_id', 'img_path', 'ori_shape', 'img_shape',
                           'scale_factor', 'art_id', 'bmd', 'age', 't_score',
                           'regression_target', 'gt_regression_target')}
        ]
    }
    

    # Class names for classification (if applicable)
    CLASS_NAMES = ['Osteoporosis', 'Osteopenia', 'Normal']
    
    # Output directory for plots
    output_dir = Path(f'{base_dir}/validation_results')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # =====================================================================
    # INITIALIZATION
    # =====================================================================
    print_gpu_info()
    
    print("Loading configuration...")
    with Timer("Config loading"):
        cfg = Config.fromfile(config_file)
        init_default_scope(cfg.get('default_scope', 'mmdet'))
    
    print("Initializing model...")
    with Timer("Model initialization"):
        model = init_detector(config_file, checkpoint_file, device='cuda:0')
    
    print(f'Model size: {sum(p.numel() for p in model.parameters())/1024**2:.2f} MB')
    print(f'Model parameter count: {sum(p.numel() for p in model.parameters()):,}')
    
    print("\nBuilding dataset...")
    dataset = DATASETS.build(dataset_cfg)
    print(f"Dataset size: {len(dataset)}")
    
    if len(dataset) == 0:
        raise ValueError("Dataset is empty! Check the annotation file path.")
    
    # Data preprocessor
    mean = cfg.model.data_preprocessor.get('mean', [-208.4])
    std = cfg.model.data_preprocessor.get('std', [387.97])
    preprocessor = DetDataPreprocessor3D(mean=mean, std=std)
    device = next(model.parameters()).device
    
    # =====================================================================
    # INFERENCE LOOP
    # =====================================================================
    all_predictions = []
    all_ground_truths = []
    all_art_ids = []
    all_ages = []
    all_t_scores = []
    all_class_labels_gt = []
    all_class_labels_pred = []
    
    print("\n" + "="*60)
    print("Processing validation samples...")
    print("="*60)
    
    total_samples = len(dataset)
    with Timer(f"Processing {total_samples} samples"):
        for sample_idx in range(total_samples):
            if (sample_idx + 1) % 20 == 0 or sample_idx == 0:
                print(f"Processing sample {sample_idx + 1}/{total_samples}...")
            
            try:
                sample = dataset[sample_idx]
                gt_val = None
                gt_class = None
                art_id = None
                age = None
                t_score = None
                
                if 'data_samples' in sample:
                    data_instance = sample['data_samples']
                    
                    # Get class label
                    if hasattr(data_instance, 'gt_class_label'):
                        gt_class = data_instance.gt_class_label
                    elif hasattr(data_instance, 'metainfo') and 'gt_class_label' in data_instance.metainfo:
                        gt_class = data_instance.metainfo['gt_class_label']
                    
                    # Get age from metainfo
                    if hasattr(data_instance, 'metainfo') and 'age' in data_instance.metainfo:
                        age = data_instance.metainfo['age']
                        if age is not None:
                            age = float(age)
                    
                    # Get T-score from metainfo
                    if hasattr(data_instance, 'metainfo') and 't_score' in data_instance.metainfo:
                        t_score = data_instance.metainfo['t_score']
                        if t_score is not None:
                            t_score = float(t_score)
                    
                    # Get regression target
                    if hasattr(data_instance, 'gt_regression_target'):
                        gt_val = data_instance.gt_regression_target
                        if isinstance(gt_val, torch.Tensor):
                            gt_val = gt_val.cpu().item()
                        elif isinstance(gt_val, np.ndarray):
                            gt_val = float(gt_val.mean())
                    elif hasattr(data_instance, 'metainfo'):
                        metainfo = data_instance.metainfo
                        if 'gt_regression_target' in metainfo:
                            gt_val = metainfo['gt_regression_target']
                            if isinstance(gt_val, (list, np.ndarray)):
                                gt_val = float(np.array(gt_val).mean())
                        elif 'bmd' in metainfo:
                            gt_val = float(metainfo['bmd'])
                        if 'art_id' in metainfo:
                            art_id = metainfo['art_id']
                
                if gt_val is None:
                    print(f"Warning: No ground truth for sample {sample_idx}, skipping...")
                    continue
                
                # Preprocess
                preprocessed_instance = sample.copy()
                preprocessed_instance['inputs'] = [preprocessed_instance['inputs']]
                preprocessed_instance['data_samples'] = [preprocessed_instance['data_samples']]
                preprocessed_data = preprocessor(preprocessed_instance)
                
                inputs = preprocessed_data['inputs'].to(device)
                data_samples = [preprocessed_data['data_samples'][0].to(device)]
                
                # Inference
                with torch.no_grad():
                    result = model.predict(inputs, data_samples, rescale=False)
                
                pred_val = None
                pred_class = None
                if isinstance(result, list) and len(result) > 0:
                    res = result[0]
                    if hasattr(res, 'pred_instances'):
                        pred_instances = res.pred_instances
                        if hasattr(pred_instances, 'regression_pred'):
                            pred_val = pred_instances.regression_pred
                            if isinstance(pred_val, torch.Tensor):
                                pred_val = pred_val.cpu().item()
                        if hasattr(pred_instances, 'labels'):
                            pred_class = pred_instances.labels
                            if isinstance(pred_class, torch.Tensor):
                                pred_class = pred_class.cpu().item()
                        elif hasattr(pred_instances, 'class_pred'):
                            pred_class = pred_instances.class_pred
                            if isinstance(pred_class, torch.Tensor):
                                pred_class = pred_class.cpu().item()
                
                if pred_val is not None:
                    all_predictions.append(pred_val)
                    all_ground_truths.append(gt_val)
                    all_art_ids.append(art_id)
                    all_ages.append(age)
                    all_t_scores.append(t_score)
                    if gt_class is not None:
                        all_class_labels_gt.append(gt_class)
                    if pred_class is not None:
                        all_class_labels_pred.append(pred_class)
                
            except Exception as e:
                print(f"Error processing sample {sample_idx}: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    print(f"\nSuccessfully processed {len(all_predictions)}/{total_samples} samples")
    
    # =====================================================================
    # COMPUTE AND DISPLAY METRICS
    # =====================================================================
    
    # Regression metrics
    if len(all_predictions) > 0:
        reg_metrics = compute_regression_metrics(all_ground_truths, all_predictions)
        print_regression_report(reg_metrics, ages=all_ages)
        plot_regression_results(reg_metrics, 
                                save_path=output_dir / 'regression_results.png')
    else:
        print("\nNo predictions collected - cannot compute regression metrics.")
    
    # Classification metrics
    if len(all_class_labels_gt) > 0 and len(all_class_labels_pred) > 0:
        if len(all_class_labels_gt) == len(all_class_labels_pred):
            clf_metrics = compute_classification_metrics(
                all_class_labels_gt, all_class_labels_pred, CLASS_NAMES
            )
            print_classification_report(clf_metrics, CLASS_NAMES)
            plot_classification_results(clf_metrics, CLASS_NAMES,
                                        save_path=output_dir / 'classification_results.png')
        else:
            print(f"\nWarning: Mismatched GT ({len(all_class_labels_gt)}) and pred ({len(all_class_labels_pred)}) class labels")
    else:
        print("\nNo classification labels collected - classification metrics skipped.")
        print("(Model may not output class predictions)")
    
    # =====================================================================
    # ADDITIONAL ANALYSIS PLOTS
    # =====================================================================
    
    # BMD by classification plot
    if len(all_predictions) > 0 and len(all_class_labels_gt) == len(all_predictions):
        outlier_mask = reg_metrics.get('outlier_mask', None) if 'reg_metrics' in dir() else None
        plot_bmd_by_classification(
            all_ground_truths, all_predictions, all_class_labels_gt, CLASS_NAMES,
            outlier_mask=reg_metrics.get('outlier_mask', None),
            save_path=output_dir / 'bmd_by_classification.png'
        )
    
    # Age analysis plots
    if len(all_ages) > 0 and any(a is not None for a in all_ages):
        class_labels = all_class_labels_gt if len(all_class_labels_gt) == len(all_predictions) else None
        plot_age_analysis(
            all_ages, all_ground_truths, all_predictions, reg_metrics['errors'],
            class_labels_gt=class_labels,
            class_names=CLASS_NAMES,
            save_path=output_dir / 'age_analysis.png'
        )
    
    # BMD vs T-score relationship analysis
    if len(all_t_scores) > 0 and any(t is not None for t in all_t_scores):
        class_labels = all_class_labels_gt if len(all_class_labels_gt) == len(all_predictions) else None
        bmd_tscore_metrics = plot_bmd_tscore_relationship(
            all_ground_truths, all_t_scores, predictions=all_predictions,
            class_labels_gt=class_labels,
            class_names=CLASS_NAMES,
            save_path=output_dir / 'bmd_tscore_relationship.png',
            ages=all_ages
        )
    
    # =====================================================================
    # SAVE DETAILED RESULTS
    # =====================================================================
    results_file = output_dir / 'validation_results.npz'
    np.savez(
        results_file,
        predictions=np.array(all_predictions),
        ground_truths=np.array(all_ground_truths),
        art_ids=np.array(all_art_ids) if all_art_ids else np.array([]),
        class_labels_gt=np.array(all_class_labels_gt) if all_class_labels_gt else np.array([]),
        class_labels_pred=np.array(all_class_labels_pred) if all_class_labels_pred else np.array([])
    )
    print(f"\nDetailed results saved to: {results_file}")
    
    # =====================================================================
    # SAVE RESULTS TO CSV
    # =====================================================================
    # Build results DataFrame
    results_df = pd.DataFrame({
        'sample_idx': range(len(all_predictions)),
        'art_id': all_art_ids if len(all_art_ids) == len(all_predictions) else [None] * len(all_predictions),
        'age': all_ages if len(all_ages) == len(all_predictions) else [None] * len(all_predictions),
        't_score': all_t_scores if len(all_t_scores) == len(all_predictions) else [None] * len(all_predictions),
        'bmd_ground_truth': all_ground_truths,
        'bmd_predicted': all_predictions,
        'regression_error': np.array(all_predictions) - np.array(all_ground_truths),
        'regression_abs_error': np.abs(np.array(all_predictions) - np.array(all_ground_truths)),
    })
    
    # Add outlier flag
    if len(all_predictions) > 0 and 'outlier_mask' in reg_metrics:
        results_df['is_outlier'] = reg_metrics['outlier_mask']
    
    # Add classification columns if available
    if len(all_class_labels_gt) == len(all_predictions):
        results_df['class_ground_truth_id'] = all_class_labels_gt
        results_df['class_ground_truth_name'] = [CLASS_NAMES[int(c)] if c is not None and int(c) < len(CLASS_NAMES) else 'Unknown' for c in all_class_labels_gt]
    
    if len(all_class_labels_pred) == len(all_predictions):
        results_df['class_predicted_id'] = all_class_labels_pred
        results_df['class_predicted_name'] = [CLASS_NAMES[int(c)] if c is not None and int(c) < len(CLASS_NAMES) else 'Unknown' for c in all_class_labels_pred]
    
    # Add classification correctness if both GT and pred are available
    if len(all_class_labels_gt) == len(all_predictions) and len(all_class_labels_pred) == len(all_predictions):
        results_df['class_correct'] = np.array(all_class_labels_gt) == np.array(all_class_labels_pred)
    
    # Save to CSV
    csv_file = output_dir / 'validation_predictions.csv'
    results_df.to_csv(csv_file, index=False)
    print(f"Predictions saved to CSV: {csv_file}")
    
    # Also save a summary statistics CSV
    summary_data = {
        'metric': [],
        'value': []
    }
    
    if len(all_predictions) > 0:
        summary_data['metric'].extend([
            'num_samples', 'mae', 'std_mae', 'mse', 'rmse', 'std_rmse', 'r2', 
            'pearson_r', 'pearson_p', 'spearman_r', 'spearman_p',
            'mean_error_bias', 'std_error', 'median_ae', 'max_ae', 'mape',
            'gt_min', 'gt_max', 'gt_mean', 'gt_std',
            'pred_min', 'pred_max', 'pred_mean', 'pred_std'
        ])
        summary_data['value'].extend([
            len(all_predictions),
            reg_metrics['mae'], reg_metrics['std_mae'],
            reg_metrics['mse'], reg_metrics['rmse'], reg_metrics['std_rmse'],
            reg_metrics['r2'], 
            reg_metrics['pearson_r'], reg_metrics['pearson_p'],
            reg_metrics['spearman_r'], reg_metrics['spearman_p'],
            reg_metrics['mean_error'], reg_metrics['std_error'],
            reg_metrics['median_ae'], reg_metrics['max_ae'], reg_metrics['mape'],
            reg_metrics['ground_truths'].min(), reg_metrics['ground_truths'].max(),
            reg_metrics['gt_mean'], reg_metrics['gt_std'],
            reg_metrics['predictions'].min(), reg_metrics['predictions'].max(),
            reg_metrics['pred_mean'], reg_metrics['pred_std']
        ])
    
    if len(all_class_labels_gt) > 0 and len(all_class_labels_pred) > 0:
        if len(all_class_labels_gt) == len(all_class_labels_pred):
            summary_data['metric'].extend([
                'classification_accuracy', 'classification_balanced_accuracy',
                'classification_weighted_kappa', 'classification_precision_macro',
                'classification_recall_macro', 'classification_f1_macro',
                'classification_f1_weighted'
            ])
            summary_data['value'].extend([
                clf_metrics['accuracy'], clf_metrics['balanced_accuracy'],
                clf_metrics['weighted_kappa'], clf_metrics['precision_macro'],
                clf_metrics['recall_macro'], clf_metrics['f1_macro'],
                clf_metrics['f1_weighted']
            ])
            # Add per-class metrics
            for i, name in enumerate(CLASS_NAMES):
                summary_data['metric'].extend([
                    f'precision_{name}', f'recall_{name}', f'f1_{name}', f'support_{name}'
                ])
                summary_data['value'].extend([
                    clf_metrics['precision_per_class'][i],
                    clf_metrics['recall_per_class'][i],
                    clf_metrics['f1_per_class'][i],
                    clf_metrics['support_per_class'][i]
                ])
    
    summary_df = pd.DataFrame(summary_data)
    summary_csv_file = output_dir / 'validation_summary_metrics.csv'
    summary_df.to_csv(summary_csv_file, index=False)
    print(f"Summary metrics saved to CSV: {summary_csv_file}")
    
    # Print preview of predictions table
    print("\n" + "="*60)
    print("PREDICTIONS TABLE PREVIEW (first 10 rows)")
    print("="*60)
    print(results_df.head(10).to_string(index=False))
    
    # =====================================================================
    # HIGHLIGHT OUTLIERS
    # =====================================================================
    if len(all_predictions) > 0 and 'outlier_mask' in reg_metrics:
        outlier_df = results_df[results_df['is_outlier'] == True].copy()
        outlier_df = outlier_df.sort_values('regression_abs_error', ascending=False)
        
        if len(outlier_df) > 0:
            print("\n" + "="*60)
            print(f"⚠️  OUTLIER PREDICTIONS ({len(outlier_df)} samples)")
            print("="*60)
            print(f"Outlier threshold (abs error): {reg_metrics['outlier_info']['upper_bound']:.4f}")
            print("\nOutliers sorted by absolute error (worst first):\n")
            
            # Select columns to display
            display_cols = ['sample_idx', 'art_id', 'bmd_ground_truth', 'bmd_predicted', 
                           'regression_error', 'regression_abs_error']
            if 'class_ground_truth_name' in outlier_df.columns:
                display_cols.append('class_ground_truth_name')
            if 'class_predicted_name' in outlier_df.columns:
                display_cols.append('class_predicted_name')
            if 'class_correct' in outlier_df.columns:
                display_cols.append('class_correct')
            
            print(outlier_df[display_cols].to_string(index=False))
            
            # Save outliers to separate CSV
            outlier_csv_file = output_dir / 'validation_outliers.csv'
            outlier_df.to_csv(outlier_csv_file, index=False)
            print(f"\nOutliers saved to CSV: {outlier_csv_file}")
            
            # Print the worst outlier details
            worst = outlier_df.iloc[0]
            print(f"\n🔴 WORST OUTLIER:")
            print(f"   Sample: {worst['art_id']} (idx: {worst['sample_idx']})")
            print(f"   Ground Truth BMD: {worst['bmd_ground_truth']:.4f}")
            print(f"   Predicted BMD:    {worst['bmd_predicted']:.4f}")
            print(f"   Error:            {worst['regression_error']:.4f}")
            print(f"   Absolute Error:   {worst['regression_abs_error']:.4f}")
        else:
            print("\n✅ No outliers detected!")


if __name__ == '__main__':
    main()
