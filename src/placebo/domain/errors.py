"""Errors raised by Placebo's domain logic and shared by the application and adapters."""


class PlaceboError(Exception):
    """Base for expected Placebo failures."""


class ExpiredCoinGeckoArchiveError(ValueError):
    """The archive has exceeded the provider's absolute acquisition age."""


class PlanUnavailable(PlaceboError):  # noqa: N818
    """The subscription does not provide the requested feature."""


class RateLimited(PlaceboError):  # noqa: N818
    """The upstream request was throttled."""


class UpstreamError(PlaceboError):
    """The upstream data could not be retrieved or interpreted."""


class InvalidUpstreamPayloadError(UpstreamError):
    """An HTTP 200 chart payload matched the requested pair but failed validation."""


class UpstreamNotFound(UpstreamError):  # noqa: N818
    """A fresh upstream response returned HTTP 404 for the requested resource."""


class CallBudgetExceeded(UpstreamError):  # noqa: N818
    """The upstream HTTP attempt budget is exhausted."""


class FreshResponseUnavailableError(UpstreamError):
    """Replay cannot satisfy a request for a fresh response."""


class ReplayMissError(UpstreamError):
    """Replay has no usable cached response for the request."""
