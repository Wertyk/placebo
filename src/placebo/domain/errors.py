"""Errors raised by Placebo's domain logic and shared by the application and adapters."""


class PlaceboError(Exception):
    """Base for expected Placebo failures."""


class PlanUnavailable(PlaceboError):  # noqa: N818
    """The subscription does not provide the requested feature."""


class RateLimited(PlaceboError):  # noqa: N818
    """The upstream request was throttled."""


class UpstreamError(PlaceboError):
    """The upstream data could not be retrieved or interpreted."""


class CallBudgetExceeded(UpstreamError):  # noqa: N818
    """The upstream HTTP attempt budget is exhausted."""


class FreshResponseUnavailableError(UpstreamError):
    """Replay cannot satisfy a request for a fresh response."""
