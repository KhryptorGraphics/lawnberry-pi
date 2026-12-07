"""Each error type carries the HTTP status the server answers with."""

import unittest

from pi5panel import errors


class ErrorStatusTests(unittest.TestCase):
    def test_statuses(self):
        self.assertEqual(errors.PanelError.status, 500)
        self.assertEqual(errors.ValidationError.status, 400)
        self.assertEqual(errors.ConflictError.status, 409)
        self.assertEqual(errors.UnavailableError.status, 503)
        self.assertEqual(errors.CommandError.status, 502)

    def test_all_are_panel_errors_with_a_message(self):
        for kind in (
            errors.ValidationError,
            errors.ConflictError,
            errors.UnavailableError,
            errors.CommandError,
        ):
            error = kind("something specific")
            self.assertIsInstance(error, errors.PanelError)
            self.assertEqual(str(error), "something specific")


if __name__ == "__main__":
    unittest.main()
