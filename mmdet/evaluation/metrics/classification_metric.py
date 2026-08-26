from collections import OrderedDict
from numbers import Number
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch
from mmengine.evaluator import BaseMetric
from mmengine.logging import MMLogger
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_fscore_support,
                             precision_score, recall_score)

from mmdet.registry import METRICS


@METRICS.register_module()
class ClassificationMetric(BaseMetric):
    """Generic classification evaluator.

    This metric computes classification quality indicators such as accuracy,
    precision, recall, F1-score, and confusion matrix between predicted classes
    and ground-truth labels.

    Args:
        metrics (str or Sequence[str]): Metrics to compute. Supported values
            include ``'accuracy'``, ``'precision'``, ``'recall'``, ``'f1'``,
            ``'confusion_matrix'``, and ``'per_class'``.
            Defaults to (``'accuracy'``, ``'precision'``, ``'recall'``, ``'f1'``).
        average (str): Averaging strategy for multi-class metrics. Options:
            - ``'macro'``: Calculate metrics for each label and find their
              unweighted mean.
            - ``'micro'``: Calculate metrics globally by counting total true
              positives, false negatives, and false positives.
            - ``'weighted'``: Calculate metrics for each label and find their
              average weighted by support (number of true instances for each label).
            - ``None``: Return metrics for each class separately.
            Defaults to ``'macro'``.
        prefix (str, optional): Prefix for metric names. Defaults to ``None``.
        collect_device (str): Device name used for result collection across
            ranks when distributed. Defaults to ``'cpu'``.
    """

    default_prefix: Optional[str] = 'classification'
    _ALLOWED_METRICS: Sequence[str] = (
        'accuracy', 'precision', 'recall', 'f1', 'confusion_matrix', 'per_class')

    def __init__(self,
                 metrics: Union[str, Sequence[str]] = ('accuracy', 'precision',
                                                       'recall', 'f1'),
                 metric_list: Optional[Union[str, Sequence[str]]] = None,
                 average: str = 'macro',
                 prefix: Optional[str] = None,
                 collect_device: str = 'cpu') -> None:
        super().__init__(collect_device=collect_device, prefix=prefix)

        if metric_list is not None:
            metrics = metric_list

        if isinstance(metrics, str):
            metrics = (metrics,)
        self.metrics = tuple(metrics)

        for metric in self.metrics:
            if metric not in self._ALLOWED_METRICS:
                raise KeyError(
                    f'Unknown metric "{metric}". '
                    f'Valid choices are {self._ALLOWED_METRICS}.')

        if average not in ('macro', 'micro', 'weighted', None):
            raise ValueError(
                f'Invalid average "{average}". '
                f'Valid choices are: "macro", "micro", "weighted", None.')

        self.average = average
        self.results: List[Dict[str, Union[int, float]]] = []

    def process(self, data_batch: Dict, data_samples: Sequence) -> None:
        """Collect predictions and targets from model outputs.

        Args:
            data_batch (dict): Unused placeholder to align BaseMetric API.
            data_samples (Sequence[:obj:`DetDataSample`]): Batch of data samples
                that contain both predictions and ground truth.
        """
        del data_batch  # Not used.

        for sample in data_samples:
            target = self._extract_target(sample)
            pred = self._extract_prediction(sample)
            print("metrics target and prediction", target, pred)
            self.results.append(
                dict(target=target.item(), prediction=pred.item()))

    def compute_metrics(
            self, results: List[Dict[str, Union[int, float]]]
    ) -> Dict[str, Union[float, np.ndarray]]:
        """Compute classification metrics from collected data."""
        if len(results) == 0:
            raise RuntimeError('No classification results to evaluate.')

        targets = np.array([item['target'] for item in results], dtype=np.int64)
        predictions = np.array([item['prediction'] for item in results],
                               dtype=np.int64)

        # Get unique classes to determine number of classes
        all_classes = np.unique(np.concatenate([targets, predictions]))
        num_classes = len(all_classes)

        metrics_dict: Dict[str, Union[float, np.ndarray]] = OrderedDict()

        if 'accuracy' in self.metrics:
            accuracy = accuracy_score(targets, predictions)
            metrics_dict['accuracy'] = float(accuracy)

        if 'precision' in self.metrics:
            if self.average is None:
                # Per-class precision
                precision = precision_score(
                    targets, predictions, labels=all_classes, average=None,
                    zero_division=0)
                for i, cls in enumerate(all_classes):
                    metrics_dict[f'precision_class_{cls}'] = float(precision[i])
            else:
                precision = precision_score(
                    targets, predictions, average=self.average,
                    zero_division=0)
                metrics_dict['precision'] = float(precision)

        if 'recall' in self.metrics:
            if self.average is None:
                # Per-class recall
                recall = recall_score(
                    targets, predictions, labels=all_classes, average=None,
                    zero_division=0)
                for i, cls in enumerate(all_classes):
                    metrics_dict[f'recall_class_{cls}'] = float(recall[i])
            else:
                recall = recall_score(
                    targets, predictions, average=self.average, zero_division=0)
                metrics_dict['recall'] = float(recall)

        if 'f1' in self.metrics:
            if self.average is None:
                # Per-class F1
                f1 = f1_score(
                    targets, predictions, labels=all_classes, average=None,
                    zero_division=0)
                for i, cls in enumerate(all_classes):
                    metrics_dict[f'f1_class_{cls}'] = float(f1[i])
            else:
                f1 = f1_score(
                    targets, predictions, average=self.average, zero_division=0)
                metrics_dict['f1'] = float(f1)

        if 'confusion_matrix' in self.metrics:
            cm = confusion_matrix(targets, predictions, labels=all_classes)
            metrics_dict['confusion_matrix'] = cm

        if 'per_class' in self.metrics:
            # Compute per-class metrics
            precision, recall, f1, support = precision_recall_fscore_support(
                targets, predictions, labels=all_classes, zero_division=0)
            for i, cls in enumerate(all_classes):
                metrics_dict[f'class_{cls}_precision'] = float(precision[i])
                metrics_dict[f'class_{cls}_recall'] = float(recall[i])
                metrics_dict[f'class_{cls}_f1'] = float(f1[i])
                metrics_dict[f'class_{cls}_support'] = int(support[i])

        return metrics_dict

    @staticmethod
    def _extract_target(sample) -> torch.Tensor:
        """Extract classification target from a data sample."""
        target = None

        if isinstance(sample, dict):
            target = sample.get('gt_class_label',
                                sample.get('gt_label', None))
            if target is None and 'metainfo' in sample:
                target = sample['metainfo'].get('gt_class_label',
                                                sample['metainfo'].get(
                                                    'gt_label', None))
        else:
            target = getattr(sample, 'gt_class_label', None)
            if target is None:
                target = getattr(sample, 'gt_label', None)
            if target is None and hasattr(sample, 'metainfo'):
                target = sample.metainfo.get('gt_class_label', None)
                if target is None:
                    target = sample.metainfo.get('gt_label', None)

        if target is None:
            raise AttributeError(
                'ClassificationMetric expects each data sample to provide '
                '`gt_class_label` or `gt_label`.')

        target = torch.as_tensor(target, dtype=torch.long)
        # Ensure it's a scalar
        if target.numel() > 1:
            target = target.flatten()[0]
        return target

    @staticmethod
    def _extract_prediction(sample) -> torch.Tensor:
        """Extract classification prediction from a data sample."""
        pred_instances = None

        if isinstance(sample, dict):
            pred_instances = sample.get('pred_instances', {})
        else:
            pred_instances = getattr(sample, 'pred_instances', None)
            if pred_instances is None and hasattr(sample, 'pred_det_instances'):
                pred_instances = sample.pred_det_instances

        if pred_instances is None:
            raise AttributeError(
                'ClassificationMetric expects predictions stored in '
                '`pred_instances`.')

        prediction = None
        if isinstance(pred_instances, dict):
            prediction = pred_instances.get('pred_class', None)
        else:
            if hasattr(pred_instances, 'pred_class'):
                prediction = pred_instances.pred_class
            elif hasattr(pred_instances, 'labels'):
                # Fallback: use labels if pred_class not available
                prediction = pred_instances.labels
                if prediction.numel() > 0:
                    prediction = prediction[0]

        if prediction is None:
            raise AttributeError(
                '`pred_instances` must contain `pred_class` for classification.')

        prediction = torch.as_tensor(prediction, dtype=torch.long)
        # Ensure it's a scalar
        if prediction.numel() > 1:
            prediction = prediction.flatten()[0]
        return prediction

    def evaluate(self, size: int) -> dict:
        metrics = super().evaluate(size)
        if metrics:
            logger = MMLogger.get_current_instance()
            if logger:
                log_items = []
                for k, v in metrics.items():
                    if isinstance(v, np.ndarray):
                        # Format confusion matrix
                        if k == 'confusion_matrix':
                            log_items.append(f'{k}:\n{v}')
                        else:
                            log_items.append(f'{k}: {v}')
                    elif isinstance(v, Number):
                        log_items.append(f'{k}: {float(v):.6f}')
                    else:
                        log_items.append(f'{k}: {v}')
                logger.info(f'Classification metrics - {", ".join(log_items)}')
        return metrics


