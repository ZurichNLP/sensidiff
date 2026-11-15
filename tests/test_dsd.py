import unittest

from benchmarks.dsd import DSDSample, Span, evaluate, mean_f1, span_f1, spans_from_labels


class DSDSampleTestCase(unittest.TestCase):

    def setUp(self):
        self.sample = DSDSample(
            id="test-0",
            raw_a="He now {{works}} in {{London}}.",
            raw_b="He now {{lives}} in {{London}}.",
            span_similarity=[0, 1],
            lang_a="en",
            lang_b="en",
        )

    def test_text(self):
        self.assertEqual("He now works in London.", self.sample.text_a)
        self.assertEqual(("He", "now", "works", "in", "London", "."), self.sample.tokens_a)

    def test_gold_labels(self):
        self.assertEqual([Span(7, 12, "works")], self.sample.dissimilar_spans_a)
        self.assertEqual((0, 0, 1, 0, 0, -1), self.sample.labels_a)
        self.assertEqual([Span(7, 12, "lives")], self.sample.dissimilar_spans_b)


class SpanF1TestCase(unittest.TestCase):

    def test_spans_from_labels(self):
        spans = spans_from_labels("He now works in London.", [0, 0.2, 0.9, 0.7, 0, 0.6])
        self.assertEqual([Span(7, 15, "works in"), Span(22, 23, ".")], spans)

    def test_no_spans(self):
        self.assertEqual(1.0, span_f1([], []))

    def test_exact_match(self):
        self.assertEqual(1.0, span_f1([Span(7, 12, "works")], [Span(7, 12, "works")]))

    def test_partial_match(self):
        self.assertAlmostEqual(2 / 3, span_f1([Span(7, 12, "works")], [Span(7, 15, "works in")]))

    def test_missing_span(self):
        self.assertEqual(0.0, span_f1([Span(7, 12, "works")], []))
        self.assertEqual(0.5, span_f1([Span(7, 12, "works"), Span(16, 22, "London")], [Span(16, 22, "London")]))

    def test_evaluate(self):
        sample_scores = [[1.0, 0.0], [0.5]]
        self.assertEqual(0.5, mean_f1(sample_scores))
        score = evaluate(sample_scores, resamples=100)
        self.assertEqual(0.5, score.value)
        self.assertEqual(100, len(score.replicates))
