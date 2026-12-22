"""Errors that map onto an HTTP status; str(error) is shown to the user."""


class PanelError(Exception):
    status = 500


class ValidationError(PanelError):
    status = 400


class ConflictError(PanelError):
    status = 409


class UnavailableError(PanelError):
    """What the request needs is not there (a backend that does not answer, absent hardware)."""

    status = 503


class CommandError(PanelError):
    """An external command, or the LawnBerry backend, failed."""

    status = 502
