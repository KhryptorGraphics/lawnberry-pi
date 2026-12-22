"""Errors with an HTTP status; str(error) is shown to the user of the socket API."""


class ImuError(Exception):
    status = 500


class ValidationError(ImuError):
    status = 400


class ConflictError(ImuError):
    status = 409


class CommandError(ImuError):
    """An external command failed."""

    status = 502


class ImuUnavailable(ImuError):
    """The sampler cannot answer right now (no bus, no samples)."""

    status = 503
