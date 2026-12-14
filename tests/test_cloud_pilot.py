"""Verify authorized pilot artifact transformations and stable pseudonymous group identity."""
import sqlite3
import hashlib
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from nids_ml.storage import cloud_pilot


class CloudPilotTests(unittest.TestCase):
    def test_group_ids_are_keyed_and_preserve_equality(self):
        group = 'a' * 64
        left = cloud_pilot.opaque_group(b'a' * 32, group)
        self.assertEqual(left, cloud_pilot.opaque_group(b'a' * 32, group))
        self.assertNotEqual(left, cloud_pilot.opaque_group(b'b' * 32, group))
        self.assertNotEqual(left, group)

    def test_sql_selection_ranks_only_authorized_rows(self):
        db = sqlite3.connect(':memory:')
        db.execute(cloud_pilot.SAMPLE_TABLE)
        for i, split in [(1, 'test'), (7, 'validation'), (9, 'train'), (11, 'test')]:
            db.execute('INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                       (i, 'd', 0, i, 's', 'g', 0, 'Normal', None, 1, split, None))
        self.assertEqual([(r[0], r[1]) for r in cloud_pilot.authorized_rows(db)], [(1, 7), (2, 9)])

    def test_cloud_test_split_has_no_selection(self):
        from nids_ml.storage.partitioned import PartitionReader
        reader = PartitionReader.__new__(PartitionReader)
        reader.manifest = {'format': cloud_pilot.MEMBER}
        with self.assertRaisesRegex(ValueError, 'CLOUD_TEST_NOT_EXPORTED'):
            reader.selection('test', None)

    def test_hdf5_layout_drops_arbitrary_metadata(self):
        self.assertEqual(set(cloud_pilot.LAYOUT), {'X', 'y', 'tensor_sha256', 'group_id', 'attack_type'})
        self.assertEqual(cloud_pilot.LAYOUT['X'], ('<f4', (20, 11, 1)))

    def test_extra_hdf5_attributes_fail_closed(self):
        import h5py

        with TemporaryDirectory() as scratch, h5py.File(Path(scratch) / 'shard.h5', 'w') as handle:
            for name in cloud_pilot.LAYOUT:
                handle.create_dataset(name, data=[0])
            handle.attrs.update({'format': cloud_pilot.SOURCE, 'label_provenance': 'mapped',
                                 'independent_ground_truth_verified': False})
            reader = cloud_pilot.CloudShardReader.__new__(cloud_pilot.CloudShardReader)
            reader._check_extra_layout(handle)
            handle['X'].attrs['endpoint'] = 'fixture'
            with self.assertRaisesRegex(ValueError, 'CLOUD_HDF5_EXTRA_METADATA'):
                reader._check_extra_layout(handle)

    def test_unexpected_sqlite_schema_fails_closed(self):
        db = sqlite3.connect(':memory:')
        db.execute(cloud_pilot.SAMPLE_TABLE)
        db.executescript(cloud_pilot.MEMBER_INDEXES)
        db.execute('CREATE TABLE leaked_metadata(value TEXT)')
        with self.assertRaisesRegex(ValueError, 'CLOUD_INDEX_SCHEMA'):
            cloud_pilot.catalog_summary(db)

    def test_local_key_path_resolves_dot_dot(self):
        from nids_ml.storage.export_cloud_pilot import fresh_paths

        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root/'staging').mkdir()
            with self.assertRaisesRegex(ValueError, 'CLOUD_FRESH_OUTPUT_AND_LOCAL_KEY'):
                fresh_paths(root/'original',root/'bundle',root/'staging/../bundle/key.bin')

    def test_same_size_substitute_index_fails_pinned_parent_check(self):
        from nids_ml.storage.export_cloud_pilot import check_parent_indexes

        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            expected = {}
            for mode in cloud_pilot.MODES:
                (root/mode).mkdir()
                (root/mode/'catalog.sqlite').write_bytes(b'original')
                expected[mode] = hashlib.sha256(b'original').hexdigest()
            check_parent_indexes(root, expected)
            (root/'iid/catalog.sqlite').write_bytes(b'excluded')
            with self.assertRaisesRegex(ValueError, 'CLOUD_APPROVED_PARENT_INDEX_SHA'):
                check_parent_indexes(root, expected)
