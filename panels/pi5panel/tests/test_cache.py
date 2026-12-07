"""A slow read is repeated only when its last result is older than the time to live."""

import threading
import unittest

from pi5panel.cache import Cached


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class CachedTests(unittest.TestCase):
    def test_reads_once_within_the_ttl_and_again_after_it(self):
        clock, calls = Clock(), []
        cached = Cached(lambda: calls.append(1) or len(calls), 5.0, monotonic=clock)
        self.assertEqual(cached.get(), 1)
        clock.now += 4.9
        self.assertEqual(cached.get(), 1)
        clock.now += 0.2
        self.assertEqual(cached.get(), 2)
        self.assertEqual(len(calls), 2)

    def test_clear_forces_a_new_read(self):
        clock, calls = Clock(), []
        cached = Cached(lambda: calls.append(1) or len(calls), 60.0, monotonic=clock)
        cached.get()
        cached.clear()
        self.assertEqual(cached.get(), 2)

    def test_a_falsy_result_is_cached_too(self):
        clock, calls = Clock(), []
        cached = Cached(lambda: calls.append(1) or 0, 60.0, monotonic=clock)
        cached.get()
        cached.get()
        self.assertEqual(len(calls), 1)

    def test_concurrent_callers_wait_for_one_read(self):
        started, release, calls = threading.Event(), threading.Event(), []

        def slow():
            calls.append(1)
            started.set()
            release.wait(5)
            return "value"

        cached = Cached(slow, 60.0)
        results = []
        threads = [threading.Thread(target=lambda: results.append(cached.get())) for _ in range(4)]
        threads[0].start()
        self.assertTrue(started.wait(5))
        for thread in threads[1:]:
            thread.start()
        release.set()
        for thread in threads:
            thread.join(5)
        self.assertEqual(results, ["value"] * 4)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
