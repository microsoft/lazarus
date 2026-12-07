import multiprocessing
import os
import tempfile
import unittest
from unittest import mock

from lazarus.utils import load_jsonl, update_config_index, write_jsonl


def write_index_rows(path, worker, start):
    start.wait()
    for number in range(20):
        update_config_index(
            path, {"config_hash": f"{worker}-{number:02d}", "value": number}
        )


class ConfigIndexTest(unittest.TestCase):
    def test_upsert_retains_other_rows_and_sorts_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "nested", "index.jsonl")
            update_config_index(path, {"config_hash": "b", "value": 1})
            update_config_index(path, {"config_hash": "a", "value": 2})
            update_config_index(path, {"config_hash": "b", "value": 3})
            self.assertEqual(
                load_jsonl(path),
                [
                    {"config_hash": "a", "value": 2},
                    {"config_hash": "b", "value": 3},
                ],
            )

    def test_concurrent_processes_do_not_lose_entries(self):
        context = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "index.jsonl")
            start = context.Event()
            workers = [
                context.Process(target=write_index_rows, args=(path, i, start))
                for i in range(4)
            ]
            for worker in workers:
                worker.start()
            start.set()
            try:
                for worker in workers:
                    worker.join(timeout=30)
                    self.assertFalse(worker.is_alive())
                    self.assertEqual(worker.exitcode, 0)
                rows = load_jsonl(path)
                self.assertEqual(len(rows), 80)
                self.assertEqual(len({row["config_hash"] for row in rows}), 80)
            finally:
                for worker in workers:
                    if worker.is_alive():
                        worker.terminate()
                        worker.join()

    def test_failed_write_preserves_complete_index_and_cleans_temporary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "index.jsonl")
            original = [{"config_hash": "a", "value": 1}]
            write_jsonl(path, original)

            def fail_write(temporary, rows):
                self.assertNotEqual(temporary, path)
                self.assertEqual(load_jsonl(path), original)
                with open(temporary, "w") as handle:
                    handle.write('{"unfinished":')
                raise OSError("disk full")

            with mock.patch("lazarus.utils.write_jsonl", side_effect=fail_write):
                with self.assertRaisesRegex(OSError, "disk full"):
                    update_config_index(path, {"config_hash": "b", "value": 2})
            self.assertEqual(load_jsonl(path), original)
            self.assertEqual(sorted(os.listdir(directory)), ["index.jsonl", "index.jsonl.lock"])


if __name__ == "__main__":
    unittest.main()
