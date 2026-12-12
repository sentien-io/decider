"""Exercise both real checkpoints with python -m unittest discover -s tests."""

import json
import unittest

from sentien_decider import Decider, HALLUCINATION, SUPPORT


class ReleaseTests(unittest.TestCase):
    def test_checkpoints(self):
        for variant, cutoff in [("small", 0.3873), ("medium", 0.3919)]:
            with self.subTest(variant=variant):
                model = Decider(variant=variant)
                pairs = [
                    ("The train leaves at noon.", "The train leaves at midnight."),
                    ("The train leaves at noon.", "The train leaves at noon."),
                    ("A long document. " * 200, "A short claim."),
                    ("An introduction.", "A long claim. " * 200),
                ]
                expected = [model.predict(*pair) for pair in pairs]
                self.assertFalse(expected[0].supported)
                self.assertTrue(expected[1].supported)
                self.assertEqual(expected[0].threshold, cutoff)
                self.assertEqual(model.predict_batch([]), [])
                for group in [pairs[:2] * 9 + pairs[:1], pairs]:
                    batch = model.predict_batch(iter(group), batch_size=2)
                    self.assertEqual(len(batch), len(group))
                    for pair, actual in zip(group, batch, strict=True):
                        single = expected[pairs.index(pair)]
                        self.assertEqual(single.supported, actual.supported)
                        self.assertEqual(json.loads(actual.to_json()), actual.to_dict())
                        for field in ('p_supported', 'p_contradicted', 'p_insufficient'):
                            self.assertAlmostEqual(getattr(single, field), getattr(actual, field), delta=1e-4)
                with self.assertRaises(ValueError):
                    model.predict_batch([('ok', '')])
                with self.assertRaises(ValueError):
                    model.predict_batch([], batch_size=0)
                self.assertEqual(model.predict_batch(pairs[:1], threshold=0, use_case='T01')[0].threshold, 0)
                evidence, claim = pairs[0]
                answer = model.systemone(state={'claim': claim, 'evidence': evidence},
                                         questions={'check': SUPPORT})['answers']['check']
                self.assertEqual(answer['choice'], 'NOT_SUPPORTED')
                self.assertAlmostEqual(sum(answer['probabilities'].values()), 1)
                risk = model.systemone(state={'response': claim, 'prompt': evidence},
                                       questions={'risk': HALLUCINATION})['answers']['risk']
                self.assertAlmostEqual(risk['noul'], 1 - expected[0].p_supported)
                with self.assertRaises(ValueError):
                    model.systemone(state={}, questions={'risk': {'type': 'noul'}})
