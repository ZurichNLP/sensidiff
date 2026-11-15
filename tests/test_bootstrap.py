import unittest

from benchmarks.bootstrap import Score, bootstrap, confidence_interval, is_significant, mean_score


class BootstrapTestCase(unittest.TestCase):

    def test_confidence_interval(self):
        self.assertEqual((25, 974), confidence_interval(range(1000)))

    def test_bootstrap_is_deterministic(self):
        items = [0.0, 1.0, 1.0, 0.5]
        score = bootstrap(items, lambda sample: sum(sample) / len(sample), resamples=50)
        self.assertEqual(0.625, score.value)
        self.assertEqual(score.replicates, bootstrap(items, lambda sample: sum(sample) / len(sample), resamples=50).replicates)

    def test_mean_score(self):
        score = mean_score([Score(0.2, [0.1, 0.3]), Score(0.4, [0.5, 0.3])])
        self.assertAlmostEqual(0.3, score.value)
        self.assertEqual([0.3, 0.3], score.replicates)

    def test_paired_test(self):
        baseline = Score(0.5, [0.4, 0.5, 0.6] * 100)
        self.assertTrue(is_significant(baseline, Score(0.6, [replicate + 0.1 for replicate in baseline.replicates])))
        self.assertFalse(is_significant(baseline, Score(0.5, [0.5, 0.5, 0.5] * 100)))
