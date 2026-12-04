"""Exercise the full controller's journal with synthetic events and no services."""
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
if os.environ.get('NIDS_SWOP_SOURCE'):
    sys.path.insert(0, str(Path(os.environ['NIDS_SWOP_SOURCE']).resolve()))

from nids_ml.adapters.swarm.full_runtime import run_controller
from nids_ml.training.full_plan import schedule

RUNS_ROOT = ROOT / 'artifacts' / 'runs'


def controller_config(round_count, pool=None):
    if pool is None:
        pool = {client: {'0': 2048 * round_count, '1': 2048 * round_count} for client in ('0', '1')}
    return dict(
        sn_url='http://127.0.0.1:8100',
        peers={'sl-a': 'http://127.0.0.1:8101', 'sl-b': 'http://127.0.0.1:8102'},
        job_id='test-full-job', model_id='sha256:' + 'a' * 64,
        initial_sha256='b' * 64, run_id='a' * 32, plan_id='sha256:' + 'c' * 64,
        pool_counts=pool, subset_cap=4096, passes=1, total_rounds=round_count,
        startup_timeout=60, round_timeout=60, poll_interval=.1, request_timeout=1,
    )


@unittest.skipUnless(find_spec('swop'), 'SWOP source is required for full controller fixtures')
class FullControllerJournalTests(unittest.TestCase):
    def test_valid_schedules_fit_with_retry_headroom(self):
        from nids_ml.adapters.swarm.controller import CNNController
        from swop.controller_io import ControllerError

        pilot_pool = {
            '0': {'0': 101913, '1': 539770},
            '1': {'0': 101916, '1': 1357658},
        }
        for rounds, pool in ((1, None), (357, pilot_pool), (3999, None), (4000, None), (4096, None)):
            with self.subTest(rounds=rounds), tempfile.TemporaryDirectory(dir=RUNS_ROOT) as scratch:
                cfg = controller_config(rounds, pool)
                _, rows = schedule(cfg['pool_counts'], cfg['subset_cap'], cfg['passes'])
                self.assertEqual(len(rows), rounds)
                output = Path(scratch) / 'controller'

                def emit_rounds(controller):
                    journal = controller.journal
                    journal.file.close()
                    journal.file = io.StringIO()
                    journal.file.fileno = lambda: 0
                    journal.event('CONTROLLER_STARTED')
                    for rid in controller.cfg.round_ids:
                        for attempt in range(controller.cfg.get_retries):
                            journal.event('GET_RETRY', path='/health', attempt=attempt + 1)
                        journal.event('CREATE_INTENT', round_id=rid)
                        journal.event('ROUND_CREATED', round_id=rid)
                        for peer in sorted(controller.cfg.peers):
                            journal.event('CLIENT_COMPLETED', receipt={'round_id': rid, 'peer_id': peer})
                        journal.event('ROUND_COMPLETED', round_id=rid)
                    journal.event('RUN_COMPLETED')
                    self.assertEqual(journal.limit, max(20000, 2 + 7 * rounds))
                    if journal.count == journal.limit:
                        with self.assertRaisesRegex(ControllerError, '^JOURNAL_LIMIT$'):
                            journal.event('GET_RETRY')
                    entries = journal.file.getvalue().splitlines()
                    self.assertEqual(len(entries), 2 + 7 * rounds)
                    self.assertEqual(json.loads(entries[-1]), {'sequence': len(entries) - 1, 'event': 'RUN_COMPLETED'})
                    return {'status': 'PASS'}

                with (patch.object(CNNController, 'run', emit_rounds),
                      patch('swop.controller_receipts.ReceiptServer', **{'return_value.start.return_value.url': cfg['sn_url']}),
                      patch('swop.controller_io.os.fsync'),
                      patch('nids_ml.adapters.swarm.full_runtime.time.sleep')):
                    self.assertEqual(run_controller(cfg, output, '127.0.0.1', 8103)['status'], 'PASS')

    def test_invalid_round_count_leaves_no_output_or_listener(self):
        from nids_ml.adapters.swarm.controller import CNNController

        cfg = controller_config(1)
        for invalid in (0, True, 4097):
            with self.subTest(rounds=invalid), tempfile.TemporaryDirectory(dir=RUNS_ROOT) as scratch:
                output = Path(scratch) / 'controller'
                with (patch('swop.controller_receipts.ReceiptServer',
                            **{'return_value.start.return_value.url': cfg['sn_url']}) as server,
                      patch.object(CNNController, 'run', side_effect=AssertionError('unexpected controller run'))):
                    with self.assertRaisesRegex(ValueError, '^FULL_CONTROLLER_ROUNDS$'):
                        run_controller(dict(cfg, total_rounds=invalid), output, '127.0.0.1', 8103)
                    server.assert_not_called()
                self.assertFalse(output.exists())

    def test_schedule_rejects_above_maximum(self):
        cfg = controller_config(4097)
        with self.assertRaises(ValueError):
            schedule(cfg['pool_counts'], cfg['subset_cap'], cfg['passes'])

    def test_failure_artifact_write_does_not_mask_primary_error(self):
        from nids_ml.adapters.swarm.controller import CNNController
        from swop.controller_io import ControllerError

        cfg = controller_config(1)
        with tempfile.TemporaryDirectory(dir=RUNS_ROOT) as scratch:
            output = Path(scratch) / 'controller'

            def write_output(path, value):
                if path.name == 'FAILED.json':
                    raise OSError('fixture disk exhausted')

            with (patch('swop.controller_receipts.ReceiptServer',
                        **{'return_value.start.return_value.url': cfg['sn_url']}),
                  patch('nids_ml.adapters.swarm.full_runtime.write_json', side_effect=write_output),
                  patch.object(CNNController, 'run', side_effect=ControllerError('JOURNAL_WRITE_FAILED'))):
                with self.assertRaisesRegex(ControllerError, '^JOURNAL_WRITE_FAILED$') as caught:
                    run_controller(cfg, output, '127.0.0.1', 8103)
            self.assertIn('fixture disk exhausted', ' '.join(caught.exception.__notes__))
            self.assertFalse((output / 'result.json').exists())
