"""Test the client-side checkpoint and receipt gate with local stand-ins for exchange results."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from nids_ml.adapters.swarm import batch_client


class RoundCompletionTests(unittest.TestCase):
    """Check that completion is reported only after the client verifies its restored global checkpoint."""
    def test_training_witness_rejects_duplicate_rows_even_with_correct_count(self):
        reader = SimpleNamespace(budget=None, batches=lambda *a, **k: (row for row in [
            {'sample_id': [9, 9], 'y': np.zeros((2, 1))},
        ]))
        witness = batch_client.TrainingBatchWitness(reader, [9, 11])
        list(witness.batches('train', 0, batch_size=64, epoch=0))
        with self.assertRaisesRegex(ValueError, 'TRAIN_OPTIMIZER_MEMBERSHIP'):
            witness.verify()

    def test_training_witness_preserves_observed_optimizer_order(self):
        reader = SimpleNamespace(budget=None, batches=lambda *a, **k: (row for row in [
            {'sample_id': [11, 9], 'y': np.zeros((2, 1))},
        ]))
        witness = batch_client.TrainingBatchWitness(reader, [9, 11])
        list(witness.batches('train', 0, batch_size=64, epoch=0))
        self.assertEqual(witness.verify(), [11, 9])

    def run_round(self, *, pilot=True, parity=0., bad_identity=False, bad_tensor=False):
        fields = ('base_version', 'base_sha256', 'global_version', 'global_sha256',
                  'base_tensor_sha256', 'training_start_tensor_sha256', 'global_tensor_sha256', 'samples')
        result = dict.fromkeys(fields, 'digest')
        result.update(round_id=1, peer_id='sl-a', global_version=1,
                      global_tensor_sha256='bad' if bad_tensor else 'digest')
        if bad_identity:
            result['peer_id'] = 'sl-b'
        cfg = dict(rounds=2, run_id='run', job_id='job', catalog_id='catalog', batch_size=64)
        if pilot:
            cfg['pilot'] = {}
        reader = SimpleNamespace(batches=lambda *a, **k: (b for b in (
            dict(X=np.zeros((2, 20, 11, 1)), y=np.zeros((2, 1)), sample_id=[12, 34]),)))
        original = SimpleNamespace(np=np, predict=lambda x: np.zeros((len(x), 1)))
        restored = SimpleNamespace(predict=lambda x: np.full((len(x), 1), parity))
        trainer = SimpleNamespace(trainer=original, spec=SimpleNamespace(identity='model'))
        calls = Mock()
        calls.save_checkpoint.return_value = {'weights_sha256': 'digest'}
        calls.restore_checkpoint.return_value = (restored, {'weights_sha256': 'digest'})
        calls.evaluate.return_value = {'overall': {}}
        self.calls = calls
        with tempfile.TemporaryDirectory() as target, patch.multiple(
            batch_client, save_checkpoint=calls.save_checkpoint, restore_checkpoint=calls.restore_checkpoint,
            evaluate=calls.evaluate, send_receipt=calls.send_receipt, phase_event=calls.phase_event,
        ):
            return batch_client.finish_round(cfg, 'sl-a', 'epoch', 1, trainer, reader, 0,
                                             Path(target), result, .5)

    def test_pilot_sends_after_checkpoint_without_running_full_validation(self):
        record = self.run_round()
        self.calls.evaluate.assert_not_called()
        names = [call[0] for call in self.calls.mock_calls]
        self.assertLess(names.index('restore_checkpoint'), names.index('send_receipt'))
        self.assertEqual(record['checkpoint_restore_max_error'], 0.)
        self.assertEqual(record['checkpoint_probe']['sample_ids'], [12, 34])

    def test_legacy_mode_evaluates_before_receipt(self):
        self.assertIn('validation', self.run_round(pilot=False))
        names = [call[0] for call in self.calls.mock_calls]
        self.assertLess(names.index('evaluate'), names.index('send_receipt'))

    def test_checkpoint_prediction_mismatch_blocks_receipt(self):
        """Reject completion when checkpoint restore changes the model's inference scores."""
        with self.assertRaisesRegex(ValueError, 'CHECKPOINT_RESTORE'):
            self.run_round(parity=.01)
        self.calls.send_receipt.assert_not_called()

    def test_checkpoint_global_tensor_mismatch_blocks_receipt(self):
        with self.assertRaisesRegex(ValueError, 'CHECKPOINT_GLOBAL_TENSOR'):
            self.run_round(bad_tensor=True)
        self.calls.send_receipt.assert_not_called()

    def test_wrong_peer_identity_blocks_receipt(self):
        with self.assertRaisesRegex(ValueError, 'ROUND_RECEIPT_IDENTITY'):
            self.run_round(bad_identity=True)
        self.calls.save_checkpoint.assert_not_called()
        self.calls.send_receipt.assert_not_called()
