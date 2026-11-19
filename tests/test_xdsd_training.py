import json
from pathlib import Path
import tempfile
import unittest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast


def tokenizer():
    raw = Tokenizer(WordLevel({'[UNK]': 0, '[CLS]': 1, '[SEP]': 2, '[PAD]': 3, 'English': 4, 'Deutsch': 5}, unk_token='[UNK]'))
    raw.pre_tokenizer = Whitespace()
    raw.post_processor = TemplateProcessing(single='[CLS] $A [SEP]', pair='[CLS] $A [SEP] $B:1 [SEP]:1', special_tokens=[('[CLS]', 1), ('[SEP]', 2)])
    return PreTrainedTokenizerFast(tokenizer_object=raw, unk_token='[UNK]', pad_token='[PAD]', cls_token='[CLS]', sep_token='[SEP]', model_max_length=128)


def record(a='English', b='Deutsch', la=None, lb=None):
    return dict(text_a=a, text_b=b, tokens_a=[a], tokens_b=[b], labels_a=[1] if la is None else la, labels_b=[-1] if lb is None else lb, lang_a='en_EN', lang_b='de_DE')


class TestEnglishOnlySupervision(unittest.TestCase):
    def test_expansion_and_token_masking(self):
        rows = [record(), record('Deutsch', 'English', [-1], [0]), record('English', 'English', [0], [1])]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for split in ('train', 'valid'):
                (path / f'{split}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            for joint in (False, True):
                from encoder.data import load_training_data
                data = load_training_data(path / 'train.jsonl', tokenizer(), two_sided=joint)
                self.assertEqual(len(data), 4)
                for item in data:
                    for word, label in zip(item['input_ids'], item['labels']):
                        if word == 5:
                            self.assertEqual(label, -100)
                    self.assertTrue(any(label != -100 for label in item['labels']))
                self.assertEqual(sum(sum(label != -100 for label in item['labels']) for item in data), 6 if joint else 4)

    def test_fully_masked_pairs_are_omitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            rows = [record(la=[-1]), record('English', 'English', [0], [1])]
            for split in ('train', 'valid'):
                (path / f'{split}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            for joint in (False, True):
                from encoder.data import load_training_data
                data = load_training_data(path / 'train.jsonl', tokenizer(), two_sided=joint)
                self.assertEqual(len(data), 2)

    def test_preparation_masks_only_non_english_sides(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from data import prepare_dsd
        samples = [
            SimpleNamespace(tokens_a=['English'], tokens_b=['Deutsch'], labels_a=[1], labels_b=[0], lang_a='en_EN', lang_b='de_DE'),
            SimpleNamespace(tokens_a=['Deutsch'], tokens_b=['English'], labels_a=[1], labels_b=[0], lang_a='de_DE', lang_b='en_EN'),
            SimpleNamespace(tokens_a=['English'], tokens_b=['English'], labels_a=[1], labels_b=[0], lang_a='en', lang_b='en'),
        ]
        with tempfile.TemporaryDirectory() as tmp, patch.object(prepare_dsd, 'DATA_DIR', Path(tmp)), patch.object(prepare_dsd.dsd, 'DSDDataset') as dataset, patch('sys.argv', ['prepare_dsd', '--setting', 'en_en_only']):
            dataset.return_value.samples.return_value = samples
            prepare_dsd.main()
            rows = [json.loads(line) for line in (Path(tmp) / 'dsd/en_en_only.jsonl').read_text().splitlines()]
        self.assertEqual(rows[0]['labels_b'], [-1])
        self.assertEqual(rows[0]['labels_a'], [1])
        self.assertEqual(rows[1]['labels_a'], [-1])
        self.assertEqual(rows[1]['labels_b'], [0])
        self.assertEqual(rows[2]['labels_a'], [1])
        self.assertEqual(rows[2]['labels_b'], [0])
