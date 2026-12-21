"""Structured errors returned to gateway clients.

Every error body has the shape::

    {"error": {"code": "...", "message": "...", "type": "...", ...}}

``code`` is the machine-readable discriminator clients should branch on —
notably ``rate_limit_exceeded`` vs ``budget_exceeded`` (both HTTP 429).
"""
from __future__ import annotations


class GatewayError(Exception):
    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        retry_after: float | None = None,
        details: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.retry_after = retry_after
        self.details = details or {}

    def to_body(self) -> dict:
        error: dict = {
            "code": self.code,
            "message": self.message,
            "type": _TYPE_BY_STATUS.get(self.status, "gateway_error"),
        }
        if self.retry_after is not None:
            error["retry_after_seconds"] = round(self.retry_after, 3)
        if self.details:
            error["details"] = self.details
        return {"error": error}


_TYPE_BY_STATUS = {
    400: "invalid_request",
    401: "authentication_error",
    404: "not_found",
    429: "rate_limit_error",
    502: "provider_error",
}
