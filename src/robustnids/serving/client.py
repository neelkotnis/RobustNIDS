"""A client for the inference service (:mod:`robustnids.serving.api`).

Used by the dashboard, and an example of calling the service from Python. It
splits large inputs into batches the service accepts and sends missing and
infinite values as ``null``.
"""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.request

import pandas as pd

from robustnids.serving.api import MAX_FLOWS

DEFAULT_URL = "http://127.0.0.1:8000"


class ServiceError(RuntimeError):
    """The service could not be reached or rejected the request."""


class ServiceClient:
    def __init__(self, url: str = DEFAULT_URL, timeout: float = 60.0) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _request(self, path: str, body: dict | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            self.url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="GET" if body is None else "POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            raise ServiceError(_describe(error)) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            raise ServiceError(
                f"The service at {self.url} is not reachable ({error}). Start it "
                "with 'uv run python -m robustnids serve'"
            ) from None

    def health(self) -> dict:
        return self._request("/health")

    def model_card(self) -> dict:
        return self._request("/model")

    def score(self, flows: pd.DataFrame, batch_size: int = MAX_FLOWS) -> pd.DataFrame:
        """Score every flow, in batches; returns one row per flow, same index.

        ``flows`` must hold the model's feature columns; other columns are
        ignored.
        """
        features = self.model_card()["features"]
        missing = [name for name in features if name not in flows.columns]
        if missing:
            raise ServiceError(f"Missing feature columns: {missing}")
        values = flows[features].astype(float)
        parts = []
        for start in range(0, len(values), batch_size):
            batch = values.iloc[start : start + batch_size]
            records = [
                {
                    name: None if math.isnan(value) or math.isinf(value) else value
                    for name, value in row.items()
                }
                for row in batch.to_dict(orient="records")
            ]
            body = self._request("/score", {"flows": records})
            parts.append(pd.DataFrame(body["results"], index=batch.index))
        if not parts:
            return pd.DataFrame(columns=["score", "alert", "strict_alert", "review"])
        return pd.concat(parts)


def _describe(error: urllib.error.HTTPError) -> str:
    """The service's own explanation of a rejected request, briefly."""
    try:
        detail = json.loads(error.read().decode("utf-8")).get("detail")
    except (ValueError, AttributeError):
        detail = None
    if isinstance(detail, list) and detail:
        first = detail[0]
        where = " / ".join(str(part) for part in first.get("loc", []))
        more = f" (and {len(detail) - 1} more)" if len(detail) > 1 else ""
        return f"Rejected by the service: {where}: {first.get('msg')}{more}"
    return f"The service answered {error.code}: {detail or error.reason}"
