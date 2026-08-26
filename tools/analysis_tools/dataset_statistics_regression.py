#!/usr/bin/env python3
"""
Dataset Statistics for Regression - Ground Truth Classification Validation

This script analyzes annotation JSON files to find discrepancies between
the ground truth classification labels and what the age-appropriate score
(T-score for age >= 50, Z-score for age < 50) indicates.

Only the first measurements are used: `bmd1`, `t_score1`, and `z_score1`.
Fields like `bmd2`, `t_score2`, and `z_score2` are ignored.
BMD1/T-score checks are counted only for subjects age >= 50.

WHO Classification Criteria (based on T-score):
- Normal:      T-score > -1.0
- Osteopenia:  -2.5 < T-score <= -1.0
- Osteoporosis: T-score <= -2.5

Usage:
    python dataset_statistics_regression.py <annotation_file.json>
    python dataset_statistics_regression.py /path/to/annotations/artillery_val.json 
"""

import argparse
import json
from pathlib import Path
from collections import defaultdict
import pandas as pd


def get_classification_from_tscore(t_score: float) -> str:
    """
    Determine the classification based on T-score using WHO criteria.
    
    WHO Classification:
    - Normal:      T-score > -1.0
    - Osteopenia:  -2.5 < T-score <= -1.0
    - Osteoporosis: T-score <= -2.5
    """
    import math
    if t_score is None:
        return None
    # Handle NaN values
    if isinstance(t_score, float) and math.isnan(t_score):
        return None
    if t_score <= -2.5:
        return 'osteoporosis'
    elif t_score <= -1.0:
        return 'osteopenia'
    else:
        return 'normal'


def get_classification_from_zscore(z_score: float) -> str:
    """
    Determine the classification based on Z-score.
    
    Z-score Classification (commonly used thresholds):
    - Normal:      Z-score > -2.0
    - Low bone density: Z-score <= -2.0
    
    Note: Z-score is typically used for premenopausal women, men under 50,
    and children. The interpretation is different from T-score.
    """
    import math
    if z_score is None:
        return None
    # Handle NaN values
    if isinstance(z_score, float) and math.isnan(z_score):
        return None
    if z_score <= -2.0:
        return 'low_bone_density'
    else:
        return 'normal'


def choose_score_type(age: float) -> str:
    """
    Choose which score type to use based on age.
    - Use Z-score for age < 50
    - Use T-score for age >= 50 or unknown age
    """
    import math
    if age is None:
        return 'unknown'
    if isinstance(age, float) and math.isnan(age):
        return 'unknown'
    try:
        return 'z' if age < 50 else 't'
    except TypeError:
        return 'unknown'


def normalize_gt_for_z(gt_class_normalized: str) -> str:
    """
    Map ground-truth class to Z-score interpretation.
    Treat any non-normal class as low bone density for Z-score comparison.
    """
    return 'normal' if gt_class_normalized == 'normal' else 'low_bone_density'


def load_annotations(json_path: str) -> dict:
    """Load and return the annotation JSON file."""
    with open(json_path, 'r') as f:
        return json.load(f)


def analyze_classification_mismatches(annotations: dict) -> dict:
    """
    Analyze the dataset for mismatches between ground truth classification
    and what T-score/Z-score values indicate.
    
    Returns a dictionary with analysis results.
    """
    results = {
        'total_samples': 0,
        'samples_over_50': 0,
        'samples_under_50': 0,
        'samples_age_unknown': 0,
        'samples_with_bmd_over_50': 0,
        'samples_with_tscore': 0,
        'samples_with_zscore': 0,
        'samples_with_relevant_score': 0,
        'age_based_mismatches': [],
        'class_distribution': defaultdict(int),
        'tscore_class_distribution': defaultdict(int),
        'score_type_counts': defaultdict(int),
        'all_samples': [],
    }
    
    images = annotations.get('images', [])
    results['total_samples'] = len(images)
    
    for img in images:
        art_id = img.get('art_id', img.get('id', 'unknown'))
        gt_class = img.get('class', '').lower().strip()
        
        # Normalize class name
        if gt_class in ['normal', 'healthy']:
            gt_class_normalized = 'normal'
        elif gt_class in ['osteopenia', 'osteopenic']:
            gt_class_normalized = 'osteopenia'
        elif gt_class in ['osteoporosis', 'osteoporotic']:
            gt_class_normalized = 'osteoporosis'
        else:
            gt_class_normalized = gt_class
        
        results['class_distribution'][gt_class_normalized] += 1
        
        # Get T-scores and Z-scores
        t_score1 = img.get('t_score1')
        z_score1 = img.get('z_score1')
        bmd1 = img.get('bmd1')
        age = img.get('age')
        
        sample_data = {
            'art_id': art_id,
            'gt_class': gt_class_normalized,
            't_score1': t_score1,
            'z_score1': z_score1,
            'bmd1': bmd1,
            'age': age,
        }
        results['all_samples'].append(sample_data)
        
        score_type = choose_score_type(age)
        if score_type == 't':
            results['samples_over_50'] += 1
            if bmd1 is not None:
                results['samples_with_bmd_over_50'] += 1
        else:
            if score_type == 'z':
                results['samples_under_50'] += 1
            else:
                results['samples_age_unknown'] += 1
        relevant_score_found = False

        if score_type == 't':
            # Check T-score 1 (age >= 50)
            if t_score1 is not None:
                results['samples_with_tscore'] += 1
                expected_class = get_classification_from_tscore(t_score1)
                if expected_class is not None:
                    relevant_score_found = True
                    results['score_type_counts']['t_score'] += 1
                    results['tscore_class_distribution'][expected_class] += 1

                    if expected_class != gt_class_normalized:
                        mismatch_info = {
                            'art_id': art_id,
                            'age': age,
                            'score_type': 't_score',
                            'score_used': 't_score1',
                            'score_value': t_score1,
                            't_score1': t_score1,
                            'z_score1': z_score1,
                            'bmd1': bmd1,
                            'gt_class': gt_class_normalized,
                            'gt_class_for_score': gt_class_normalized,
                            'expected_class': expected_class,
                            'mismatch_severity': get_mismatch_severity(gt_class_normalized, expected_class),
                        }
                        results['age_based_mismatches'].append(mismatch_info)

        elif score_type == 'z':
            # Check Z-score 1 (age < 50)
            if z_score1 is not None:
                results['samples_with_zscore'] += 1
                expected_class_z = get_classification_from_zscore(z_score1)
                if expected_class_z is not None:
                    relevant_score_found = True
                    results['score_type_counts']['z_score'] += 1
                    gt_class_for_z = normalize_gt_for_z(gt_class_normalized)

                    if expected_class_z != gt_class_for_z:
                        mismatch_info = {
                            'art_id': art_id,
                            'age': age,
                            'score_type': 'z_score',
                            'score_used': 'z_score1',
                            'score_value': z_score1,
                            't_score1': t_score1,
                            'z_score1': z_score1,
                            'bmd1': bmd1,
                            'gt_class': gt_class_normalized,
                            'gt_class_for_score': gt_class_for_z,
                            'expected_class': expected_class_z,
                            'mismatch_severity': 'Z-SCORE',
                        }
                        results['age_based_mismatches'].append(mismatch_info)

        if relevant_score_found:
            results['samples_with_relevant_score'] += 1
    
    return results


def get_mismatch_severity(gt_class: str, expected_class: str) -> str:
    """
    Determine the severity of classification mismatch.
    
    Severity levels:
    - CRITICAL: Normal vs Osteoporosis (missed severe disease or false alarm)
    - HIGH: Osteopenia vs Osteoporosis (one step wrong)
    - MODERATE: Normal vs Osteopenia (one step wrong)
    """
    class_order = {'normal': 0, 'osteopenia': 1, 'osteoporosis': 2}
    
    gt_level = class_order.get(gt_class, -1)
    exp_level = class_order.get(expected_class, -1)
    
    if gt_level == -1 or exp_level == -1:
        return 'UNKNOWN'
    
    diff = abs(gt_level - exp_level)
    
    if diff == 2:
        return 'CRITICAL'
    elif diff == 1:
        if (gt_class == 'normal' and expected_class == 'osteopenia') or \
           (gt_class == 'osteopenia' and expected_class == 'normal'):
            return 'MODERATE'
        else:
            return 'HIGH'
    else:
        return 'NONE'


def print_results(results: dict, output_dir: Path = None):
    """Print the analysis results in a formatted way."""
    
    print("\n" + "="*70)
    print("DATASET CLASSIFICATION ANALYSIS - GROUND TRUTH VALIDATION")
    print("="*70)
    
    # Overall statistics
    print(f"\n📊 DATASET OVERVIEW")
    print("-"*50)
    print(f"Total samples:           {results['total_samples']}")
    print(f"Samples age >= 50:       {results['samples_over_50']}")
    print(f"Samples age < 50:        {results['samples_under_50']}")
    print(f"Samples age unknown:     {results['samples_age_unknown']}")
    print(f"Samples with BMD1 (>=50): {results['samples_with_bmd_over_50']}")
    print(f"Samples with T-score (>=50): {results['samples_with_tscore']}")
    print(f"Samples with Z-score (<50):  {results['samples_with_zscore']}")
    print(f"Samples with relevant score: {results['samples_with_relevant_score']}")
    if results['score_type_counts']:
        t_count = results['score_type_counts'].get('t_score', 0)
        z_count = results['score_type_counts'].get('z_score', 0)
        print(f"Score usage (checks):    T-score={t_count}, Z-score={z_count}")
    
    # Class distribution from labels
    print(f"\n📈 GROUND TRUTH CLASS DISTRIBUTION (from labels)")
    print("-"*50)
    for cls, count in sorted(results['class_distribution'].items()):
        pct = 100 * count / results['total_samples'] if results['total_samples'] > 0 else 0
        print(f"  {cls:15s}: {count:5d} ({pct:5.1f}%)")
    
    # Class distribution from T-scores
    if results['tscore_class_distribution']:
        print(f"\n📈 EXPECTED CLASS DISTRIBUTION (from T-score, age >= 50)")
        print("-"*50)
        for cls, count in sorted(results['tscore_class_distribution'].items()):
            pct = 100 * count / results['samples_with_tscore'] if results['samples_with_tscore'] > 0 else 0
            print(f"  {cls:15s}: {count:5d} ({pct:5.1f}%)")
    
    # Age-based mismatches
    print(f"\n⚠️  AGE-BASED MISMATCHES: {len(results['age_based_mismatches'])}")
    print("-"*50)
    if results['age_based_mismatches']:
        t_mismatches = [m for m in results['age_based_mismatches'] if m['score_type'] == 't_score']
        z_mismatches = [m for m in results['age_based_mismatches'] if m['score_type'] == 'z_score']

        if t_mismatches:
            print(f"\n  🔎 T-score mismatches ({len(t_mismatches)} cases):")
            by_severity = defaultdict(list)
            for m in t_mismatches:
                by_severity[m['mismatch_severity']].append(m)

            for severity in ['CRITICAL', 'HIGH', 'MODERATE', 'UNKNOWN']:
                if by_severity[severity]:
                    print(f"\n    🔴 {severity} ({len(by_severity[severity])} cases):")
                    for m in sorted(by_severity[severity], key=lambda x: x['score_value'] or 0):
                        print(f"      {m['art_id']:12s} | {m['score_used']}={m['score_value']:+6.2f} | "
                              f"GT: {m['gt_class']:12s} | Expected: {m['expected_class']:12s}")

        if z_mismatches:
            print(f"\n  🔎 Z-score mismatches ({len(z_mismatches)} cases):")
            for m in sorted(z_mismatches, key=lambda x: x['score_value'] or 0):
                print(f"      {m['art_id']:12s} | {m['score_used']}={m['score_value']:+6.2f} | "
                      f"GT(Z): {m['gt_class_for_score']:17s} | Expected: {m['expected_class']:17s}")
    else:
        print("  ✅ No mismatches found!")
    
    # Summary
    total_issues = len(results['age_based_mismatches'])
    t_mismatch_count = sum(1 for m in results['age_based_mismatches'] if m['score_type'] == 't_score')
    z_mismatch_count = sum(1 for m in results['age_based_mismatches'] if m['score_type'] == 'z_score')
    print(f"\n{'='*70}")
    print(f"SUMMARY")
    print(f"{'='*70}")
    print(f"Total age-based classification mismatches: {total_issues}")
    print(f"  - T-score mismatches: {t_mismatch_count}")
    print(f"  - Z-score mismatches: {z_mismatch_count}")
    
    if total_issues > 0 and results['samples_with_relevant_score'] > 0:
        mismatch_rate = 100 * total_issues / results['samples_with_relevant_score']
        print(f"\nMismatch rate (age-based): {mismatch_rate:.1f}%")
        print("\n⚠️  WARNING: Ground truth labels may need review!")
    else:
        print("\n✅ All ground truth classifications match age-based score values!")
    
    # Save to CSV if output_dir provided
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save all samples
        if results['all_samples']:
            df_all = pd.DataFrame(results['all_samples'])
            df_all['score_type'] = df_all['age'].apply(choose_score_type)
            df_all['gt_class_for_score'] = df_all.apply(
                lambda row: normalize_gt_for_z(row['gt_class']) if row['score_type'] == 'z' else row['gt_class'],
                axis=1
            )
            df_all['expected_class_from_age'] = df_all.apply(
                lambda row: get_classification_from_zscore(row['z_score1'])
                if row['score_type'] == 'z'
                else (get_classification_from_tscore(row['t_score1']) if row['score_type'] == 't' else None),
                axis=1
            )
            df_all['matches_age_score'] = df_all['gt_class_for_score'] == df_all['expected_class_from_age']
            
            all_samples_file = output_dir / 'all_samples_analysis.csv'
            df_all.to_csv(all_samples_file, index=False)
            print(f"\n📁 All samples saved to: {all_samples_file}")
        
        # Save age-based mismatches
        if results['age_based_mismatches']:
            df_mismatch = pd.DataFrame(results['age_based_mismatches'])
            mismatch_file = output_dir / 'age_based_mismatches.csv'
            df_mismatch.to_csv(mismatch_file, index=False)
            print(f"📁 Age-based mismatches saved to: {mismatch_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Analyze annotation JSON files for age-based classification mismatches (T-score for >=50, Z-score for <50)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
WHO Classification Criteria (based on T-score, age >= 50):
    - Normal:       T-score > -1.0
    - Osteopenia:   -2.5 < T-score <= -1.0
    - Osteoporosis: T-score <= -2.5

Z-score Criteria (age < 50):
    - Normal:           Z-score > -2.0
    - Low bone density: Z-score <= -2.0

Examples:
  python dataset_statistics_regression.py /path/to/annotations.json
  python dataset_statistics_regression.py /path/to/annotations.json --output-dir ./results
        """
    )
    
    parser.add_argument(
        'annotation_file',
        type=str,
        help='Path to the annotation JSON file'
    )
    
    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default=None,
        help='Directory to save CSV output files (optional)'
    )
    
    args = parser.parse_args()
    
    # Check if file exists
    json_path = Path(args.annotation_file)
    if not json_path.exists():
        print(f"❌ Error: File not found: {json_path}")
        return 1
    
    print(f"Loading annotations from: {json_path}")
    
    # Load and analyze
    annotations = load_annotations(json_path)
    results = analyze_classification_mismatches(annotations)
    
    # Print results
    print_results(results, args.output_dir)
    
    return 0


if __name__ == '__main__':
    exit(main())
