"""The single place programs are started: no shell, stdin for secrets, a bounded run time."""

import sys
import unittest

from pi5panel.runner import CommandResult, failure_text, run_command


class RunCommandTests(unittest.TestCase):
    def test_captures_output_and_exit_code(self):
        result = run_command(
            [
                sys.executable,
                "-c",
                "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)",
            ]
        )
        self.assertEqual(result, CommandResult(3, "out\n", "err\n"))

    def test_input_goes_to_stdin_not_argv(self):
        result = run_command(
            [sys.executable, "-c", "import sys; print(sys.stdin.read().upper())"], input="quiet"
        )
        self.assertEqual(result.stdout.strip(), "QUIET")

    def test_no_input_means_an_empty_stdin(self):
        result = run_command([sys.executable, "-c", "import sys; print(repr(sys.stdin.read()))"])
        self.assertEqual(result.stdout.strip(), "''")

    def test_arguments_are_not_interpreted_by_a_shell(self):
        result = run_command(
            [sys.executable, "-c", "import sys; print(sys.argv[1])", "$(echo hi); echo *"]
        )
        self.assertEqual(result.stdout.strip(), "$(echo hi); echo *")

    def test_a_timeout_is_exit_124_and_names_the_program(self):
        result = run_command([sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.3)
        self.assertEqual(result.returncode, 124)
        self.assertIn("timed out", result.stderr)

    def test_a_missing_program_is_exit_127(self):
        result = run_command(["/nonexistent/pi5panel-test-program"])
        self.assertEqual(result.returncode, 127)
        self.assertIn("pi5panel-test-program", result.stderr)

    def test_messages_do_not_depend_on_the_locale(self):
        result = run_command([sys.executable, "-c", "import os; print(os.environ['LC_ALL'])"])
        self.assertEqual(result.stdout.strip(), "C")

    def test_undecodable_output_is_replaced_not_raised(self):
        result = run_command(
            [sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'a\\xffb')"]
        )
        self.assertEqual(result.stdout, "a\ufffdb")


class FailureTextTests(unittest.TestCase):
    def test_last_stderr_line(self):
        self.assertEqual(failure_text(CommandResult(1, "", "first\nsecond\n"), "x"), "second")

    def test_falls_back_to_stdout_then_a_sentence(self):
        self.assertEqual(failure_text(CommandResult(1, "only out\n", ""), "x"), "only out")
        self.assertEqual(
            failure_text(CommandResult(4, "", ""), "wpa_cli scan"), "wpa_cli scan failed (exit 4)."
        )


if __name__ == "__main__":
    unittest.main()
