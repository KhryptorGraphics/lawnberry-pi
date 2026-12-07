"""Background jobs: one at a time, a recorded outcome, and no exception escapes the thread."""

import contextlib
import io
import threading
import unittest

from pi5panel.errors import ConflictError, PanelError, ValidationError
from pi5panel.jobs import FAILED, ROLLED_BACK, SUCCEEDED, JobSlot


def inline(work):
    work()


class JobSlotTests(unittest.TestCase):
    def test_a_job_that_succeeds(self):
        slot = JobSlot(spawn=inline, wall=lambda: 10.0)

        def work(job):
            job.step("first")
            job.step("second")
            return SUCCEEDED, "done"

        slot.start("join", "Joining x", work)
        current = slot.current()
        self.assertEqual(current["state"], SUCCEEDED)
        self.assertEqual(current["message"], "done")
        self.assertEqual(current["steps"], ["first", "second"])
        self.assertEqual(current["kind"], "join")
        self.assertEqual(current["finished_at"], 10.0)
        self.assertFalse(slot.busy)

    def test_a_rolled_back_job_keeps_its_state(self):
        slot = JobSlot(spawn=inline)
        slot.start("join", "Joining x", lambda job: (ROLLED_BACK, "it is back"))
        self.assertEqual(slot.current()["state"], ROLLED_BACK)

    def test_a_panel_error_ends_the_job_as_failed_with_its_text(self):
        slot = JobSlot(spawn=inline)

        def work(job):
            raise ValidationError("not acceptable")

        slot.start("join", "Joining x", work)
        self.assertEqual(slot.current()["state"], FAILED)
        self.assertEqual(slot.current()["message"], "not acceptable")

    def test_an_unexpected_exception_is_reported_not_raised(self):
        slot = JobSlot(spawn=inline)

        def work(job):
            raise RuntimeError("boom")

        with contextlib.redirect_stderr(io.StringIO()):  # the traceback is printed for the journal
            slot.start("join", "Joining x", work)
        self.assertEqual(slot.current()["state"], FAILED)
        self.assertIn("RuntimeError: boom", slot.current()["message"])

    def test_a_running_job_reports_running(self):
        release, threads = threading.Event(), []

        def spawn(work):
            threads.append(threading.Thread(target=work, daemon=True))
            threads[-1].start()

        slot = JobSlot(spawn=spawn)
        public = slot.start(
            "join", "Joining a", lambda job: (release.wait(5), (SUCCEEDED, "ok"))[1]
        )
        self.assertEqual(public["state"], "running")
        self.assertIsNone(public["finished_at"])
        release.set()
        threads[0].join(5)
        self.assertEqual(slot.current()["state"], SUCCEEDED)

    def test_a_second_job_is_refused_while_one_runs(self):
        release = threading.Event()
        threads = []

        def spawn(work):
            thread = threading.Thread(target=work, daemon=True)
            threads.append(thread)
            thread.start()

        slot = JobSlot(spawn=spawn)
        slot.start("join", "Joining a", lambda job: (release.wait(5), (SUCCEEDED, "ok"))[1])
        self.assertTrue(slot.busy)
        with self.assertRaises(ConflictError) as raised:
            slot.start("forget", "Forgetting b", lambda job: (SUCCEEDED, "ok"))
        self.assertIn("Joining a", str(raised.exception))
        release.set()
        threads[0].join(5)
        self.assertFalse(slot.busy)
        slot.start("forget", "Forgetting b", lambda job: (SUCCEEDED, "ok"))  # free again

    def test_job_ids_increase(self):
        slot = JobSlot(spawn=inline)
        first = slot.start("a", "A", lambda job: (SUCCEEDED, ""))["id"]
        second = slot.start("b", "B", lambda job: (SUCCEEDED, ""))["id"]
        self.assertGreater(second, first)

    def test_no_job_yet(self):
        slot = JobSlot(spawn=inline)
        self.assertIsNone(slot.current())
        self.assertFalse(slot.busy)

    def test_panel_error_is_the_base_of_what_jobs_catch(self):
        self.assertTrue(issubclass(ConflictError, PanelError))


if __name__ == "__main__":
    unittest.main()
