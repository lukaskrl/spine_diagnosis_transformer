import os
import math
from unittest import TestCase

import torch
from mmengine.structures import InstanceData

from mmdet.structures import DetDataSample
from mmdet.evaluation import RegressionMetric


class TestRegressionMetric(TestCase):

    def setUp(self):
        self.metric = RegressionMetric(
            metrics=('mae', 'mse', 'rmse', 'r2', 'mape'))

    def _build_sample(self,
                      target,
                      prediction,
                      use_metainfo: bool = False,
                      use_bmd_pred: bool = False):
        sample = DetDataSample()
        if use_metainfo:
            sample.set_metainfo(dict(gt_regression_target=target))
        else:
            sample.gt_regression_target = torch.tensor([target],
                                                       dtype=torch.float32)

        if use_bmd_pred:
            pred_instances = InstanceData(
                bmd_pred=torch.tensor([prediction], dtype=torch.float32))
        else:
            pred_instances = InstanceData(
                regression_pred=torch.tensor([prediction],
                                             dtype=torch.float32))
        sample.pred_instances = pred_instances
        return sample

    def test_invalid_metric(self):
        with self.assertRaisesRegex(KeyError, 'Unknown metric'):
            RegressionMetric(metrics='invalid')

    def test_process_and_evaluate(self):
        sample1 = self._build_sample(target=1.0, prediction=1.1)
        sample2 = self._build_sample(
            target=2.0, prediction=1.9, use_metainfo=True, use_bmd_pred=True)

        self.metric.process({}, [sample1, sample2])
        eval_results = self.metric.evaluate(size=2)

        self.assertAlmostEqual(eval_results['regression/mae'], 0.1, places=6)
        self.assertAlmostEqual(eval_results['regression/mse'], 0.01, places=6)
        self.assertAlmostEqual(eval_results['regression/rmse'], 0.1, places=6)
        self.assertAlmostEqual(eval_results['regression/r2'], 0.96, places=6)
        self.assertAlmostEqual(eval_results['regression/mape'], 7.5, places=5)

    def test_missing_target(self):
        sample = DetDataSample()
        sample.pred_instances = InstanceData(
            regression_pred=torch.tensor([1.0]))
        with self.assertRaisesRegex(AttributeError,
                                    'gt_regression_target'):
            self.metric.process({}, [sample])

    def test_missing_prediction(self):
        sample = DetDataSample()
        sample.gt_regression_target = torch.tensor([1.0])
        sample.pred_instances = InstanceData()
        with self.assertRaisesRegex(AttributeError, '`pred_instances`'):
            self.metric.process({}, [sample])

    def test_empty_results(self):
        metric = RegressionMetric()
        with self.assertRaisesRegex(RuntimeError, 'No regression results'):
            metric.evaluate(size=0)

    def test_mape_with_zero_targets(self):
        metric = RegressionMetric(metrics=('mape', ))
        sample = self._build_sample(target=0.0, prediction=1.0)
        metric.process({}, [sample])
        eval_results = metric.evaluate(size=1)
        self.assertTrue(math.isnan(eval_results['regression/mape']))
