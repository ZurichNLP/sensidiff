import unittest

from llm.utils import extract_labels, is_pass, tokenize, tokenize_dsd


class SpanMarkingTestCase(unittest.TestCase):

    def test_tokenize(self):
        self.assertEqual(("Celtic", "won", "1", ":", "0", ",", "in", "extra", "-", "time", "."), tokenize("Celtic won 1:0, in extra-time."))

    def test_extract_labels(self):
        text = "Celtic defeated Everton 1–0 in the final, on 10 June 1938."
        marked_text = "Celtic defeated {{Everton}} 1–0 in the final, {{on 10 June 1938}}."
        tokens = tokenize(text)
        labels = extract_labels(text, marked_text)
        self.assertEqual(len(tokens), len(labels))
        self.assertEqual(["Everton", "on", "10", "June", "1938"], [token for token, label in zip(tokens, labels) if label])

    def test_pass(self):
        self.assertTrue(is_pass(' "Pass" '))
        self.assertFalse(is_pass("He passed."))
        self.assertEqual((0, 0, 0, 0, 0), extract_labels("If Elvis can do it", "pass"))

    def test_text_not_reproduced(self):
        self.assertEqual((0, 0, 0), extract_labels("He works here", "He {{works}} here now"))

    def test_dsd_tokenization(self):
        text = "There are depots at Quilpie and Roma."
        labels = extract_labels(text, "There are depots at {{Quilpie and Roma}}.", tokenize_dsd)
        self.assertEqual((0, 0, 0, 0, 1, 1, 1, 0), labels)
