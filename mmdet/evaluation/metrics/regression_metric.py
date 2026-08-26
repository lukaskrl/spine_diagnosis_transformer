import math
from collections import OrderedDict
from numbers import Number
from typing import Dict, Iterable, List, Optional, Sequence, Union

import torch
from mmengine.evaluator import BaseMetric
from mmengine.logging import MMLogger

from mmdet.registry import METRICS


@METRICS.register_module()
class RegressionMetric(BaseMetric):
    """Generic regression evaluator.

    This metric computes scalar regression quality indicators such as MAE, MSE,
    RMSE, R², and MAPE between predicted values and ground-truth targets.

    Args:
        metrics (str or Sequence[str]): Metrics to compute. Supported values
            include ``'mae'``, ``'mse'``, ``'rmse'``, ``'r2'``, and ``'mape'``.
            Defaults to (``'mae'``, ``'mse'``, ``'rmse'``, ``'r2'``).
        prefix (str, optional): Prefix for metric names. Defaults to ``None``.
        collect_device (str): Device name used for result collection across
            ranks when distributed. Defaults to ``'cpu'``.
    """

    default_prefix: Optional[str] = 'regression'
    _ALLOWED_METRICS: Sequence[str] = ('mae', 'mse', 'rmse', 'r2', 'mape')

    def __init__(self,
                 metrics: Union[str, Sequence[str]] = ('mae', 'mse', 'rmse',
                                                       'r2'),
                 metric_list: Optional[Union[str, Sequence[str]]] = None,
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

        self.results: List[Dict[str, float]] = []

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
            self.results.append(
                dict(target=target.item(), prediction=pred.item()))

    def compute_metrics(self, results: List[Dict[str, float]]
                        ) -> Dict[str, float]:
        """Compute regression metrics from collected data."""
        if len(results) == 0:
            raise RuntimeError('No regression results to evaluate.')

        targets = torch.tensor([item['target'] for item in results],
                               dtype=torch.float64)
        predictions = torch.tensor([item['prediction'] for item in results],
                                   dtype=torch.float64)

        metrics_dict: Dict[str, float] = OrderedDict()

        if 'mae' in self.metrics:
            mae = torch.mean(torch.abs(predictions - targets))
            metrics_dict['mae'] = mae.item()

        if 'mse' in self.metrics or 'rmse' in self.metrics:
            mse = torch.mean(torch.square(predictions - targets))
            if 'mse' in self.metrics:
                metrics_dict['mse'] = mse.item()
            if 'rmse' in self.metrics:
                metrics_dict['rmse'] = torch.sqrt(mse).item()

        if 'r2' in self.metrics:
            ss_res = torch.sum(torch.square(predictions - targets))
            ss_tot = torch.sum(
                torch.square(targets - torch.mean(targets)))
            if ss_tot.item() < torch.finfo(torch.float64).eps:
                metrics_dict['r2'] = 1.0 if ss_res.item() < torch.finfo(
                    torch.float64).eps else 0.0
            else:
                metrics_dict['r2'] = (1.0 - ss_res / ss_tot).item()

        if 'mape' in self.metrics:
            eps = torch.finfo(torch.float64).eps
            valid_mask = torch.abs(targets) > eps
            if torch.any(valid_mask):
                mape = torch.mean(
                    torch.abs(
                        (predictions[valid_mask] - targets[valid_mask]) /
                        targets[valid_mask])) * 100.0
                metrics_dict['mape'] = mape.item()
            else:
                metrics_dict['mape'] = math.nan

        return metrics_dict

    @staticmethod
    def _extract_target(sample) -> torch.Tensor:
        """Extract regression target from a data sample."""
        if isinstance(sample, dict):
            target = sample.get('gt_regression_target',
                                sample.get('regression_target', None))
        else:
            target = getattr(sample, 'gt_regression_target', None)
            if target is None and hasattr(sample, 'metainfo'):
                target = sample.metainfo.get('gt_regression_target', None)

        if target is None:
            raise AttributeError(
                'RegressionMetric expects each data sample to provide `gt_regression_target`.'
            )

        target = torch.as_tensor(target, dtype=torch.float32)
        return target.reshape(-1).mean()

    @staticmethod
    def _extract_prediction(sample) -> torch.Tensor:
        """Extract regression prediction from a data sample."""
        if isinstance(sample, dict):
            pred_instances = sample.get('pred_instances', {})
        else:
            pred_instances = getattr(sample, 'pred_instances', None)
            if pred_instances is None and hasattr(sample, 'pred_det_instances'):
                pred_instances = sample.pred_det_instances

        if pred_instances is None:
            raise AttributeError(
                'RegressionMetric expects predictions stored in `pred_instances`.'
            )

        prediction = None
        if isinstance(pred_instances, dict):
            prediction = pred_instances.get('regression_pred',
                                            pred_instances.get('bmd_pred'))
        else:
            if hasattr(pred_instances, 'regression_pred'):
                prediction = pred_instances.regression_pred
            elif hasattr(pred_instances, 'bmd_pred'):
                prediction = pred_instances.bmd_pred

        if prediction is None:
            raise AttributeError(
                '`pred_instances` must contain `regression_pred` for regression.'
            )

        prediction = torch.as_tensor(prediction, dtype=torch.float32)
        return prediction.reshape(-1).mean()

    def evaluate(self, size: int) -> dict:
        metrics = super().evaluate(size)
        if metrics:
            logger = MMLogger.get_current_instance()
            if logger:
                log_items = ', '.join(
                    f'{k}: {float(v):.6f}' if isinstance(v, Number) else
                    f'{k}: {v}' for k, v in metrics.items())
                logger.info(f'Regression metrics - {log_items}')
        return metrics