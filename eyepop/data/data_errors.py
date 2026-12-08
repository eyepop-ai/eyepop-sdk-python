import json
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import aiohttp

TOKEN_VALIDITY_TOO_SHORT = "token_validity_too_short"
BEARER_TOKEN_REQUIRED = "bearer_token_required"
JOB_TOKEN_REFUSED = "job_token_refused"
TOKEN_ACCOUNT_MISMATCH = "token_account_mismatch"


class DataApiError(Exception):
    """A non-2xx answer of the Data API.

    `detail` is the API's JSON `detail` (a string or an object), `code` its `detail.code` when it has one,
    e.g. `token_validity_too_short`, whose `detail` also carries `expires_in_s` and `required_s`.
    """

    status: int
    code: str | None
    detail: Any

    def __init__(self, status: int, code: str | None, detail: Any):
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.code = code
        self.detail = detail

    @classmethod
    def from_response_error(cls, error: aiohttp.ClientResponseError) -> "DataApiError":
        detail = _detail(error.message)
        code = detail.get("code") if isinstance(detail, dict) else None
        return cls(error.status, code if isinstance(code, str) else None, detail)


def _detail(body: str) -> Any:
    try:
        parsed = json.loads(body)
    except ValueError:
        return body
    return parsed.get("detail", parsed) if isinstance(parsed, dict) else parsed


@asynccontextmanager
async def data_api_errors() -> AsyncIterator[None]:
    """Raise a non-2xx answer of the block's requests as a `DataApiError`."""
    try:
        yield
    except DataApiError:
        raise
    except aiohttp.ClientResponseError as error:
        raise DataApiError.from_response_error(error) from error
