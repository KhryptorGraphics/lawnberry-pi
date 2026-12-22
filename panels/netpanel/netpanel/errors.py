"""Errors that map onto an HTTP status; str(error) is shown to the user."""


class PanelError(Exception):
    status = 500


class ValidationError(PanelError):
    status = 400


class ConflictError(PanelError):
    status = 409


class CommandError(PanelError):
    """An external command (nmcli, busctl) failed."""

    status = 502
