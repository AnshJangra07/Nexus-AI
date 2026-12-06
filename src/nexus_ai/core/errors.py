"""Domain errors. The API layer maps these to HTTP status codes."""


class NexusError(Exception):
    status_code = 400
    code = "bad_request"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class AuthenticationError(NexusError):
    status_code = 401
    code = "unauthenticated"


class PermissionDenied(NexusError):
    status_code = 403
    code = "forbidden"


class NotFound(NexusError):
    status_code = 404
    code = "not_found"


class Conflict(NexusError):
    status_code = 409
    code = "conflict"


class PayloadTooLarge(NexusError):
    status_code = 413
    code = "payload_too_large"


class UnsupportedMedia(NexusError):
    status_code = 415
    code = "unsupported_media"


class Unprocessable(NexusError):
    status_code = 422
    code = "unprocessable"


class RateLimited(NexusError):
    status_code = 429
    code = "rate_limited"

    def __init__(self, message: str, retry_after: int = 60):
        super().__init__(message)
        self.retry_after = retry_after


class ServiceUnavailable(NexusError):
    status_code = 503
    code = "unavailable"
