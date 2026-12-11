"""The inference service: a small FastAPI application around one built detector.

Endpoints (``GET /`` redirects to the interactive documentation at ``/docs``):

- ``GET /health``: whether the service is up, and which model and commit it serves;
- ``GET /model``: the model card;
- ``POST /score``: attack scores and flags for up to ``MAX_FLOWS`` flow records.

A request must give every feature the model card lists, by name, as a number
or ``null``, and nothing else; anything else is rejected with a 422 response
naming the offending flow and field. ``null``, like the ``Infinity`` that
CICFlowMeter writes for zero-duration rates, is treated as missing, exactly as
in training.

The service has no authentication, TLS or rate limiting and listens on
127.0.0.1 by default: it is for local use (docs/SERVING.md, section 3).
"""

# No ``from __future__ import annotations``: FastAPI reads the request type of
# /score from its annotation, and that type is built at run time.
import time
from typing import Annotated

import pandas as pd
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, Strict, create_model

from robustnids import __version__
from robustnids.serving.detector import FLAGS, Detector

MAX_FLOWS = 10_000

# Numbers only: strings and booleans are rejected rather than converted.
FeatureValue = Annotated[float | None, Strict()]


class FlowScore(BaseModel):
    score: float = Field(description="Attack score from 0 to 1")
    alert: bool = Field(description=FLAGS["alert"])
    strict_alert: bool = Field(description=FLAGS["strict_alert"])
    review: bool = Field(description=FLAGS["review"])


class ScoreResponse(BaseModel):
    model: str = Field(description="Name of the served model")
    commit: str = Field(description="Commit the model was built from")
    flows: int = Field(description="Number of flows scored")
    scoring_ms: float = Field(description="Time spent scoring, in milliseconds")
    results: list[FlowScore] = Field(description="One result per flow, in order")


class Health(BaseModel):
    status: str
    model: str
    commit: str


def request_model(features: list[str]) -> type[BaseModel]:
    """The request schema: a list of flows with exactly these features."""
    flow = create_model(
        "Flow",
        __config__=ConfigDict(extra="forbid", allow_inf_nan=True),
        **{name: (FeatureValue, ...) for name in features},
    )
    return create_model(
        "ScoreRequest",
        __config__=ConfigDict(extra="forbid"),
        flows=(
            list[flow],
            Field(min_length=1, max_length=MAX_FLOWS, description="Flow records"),
        ),
    )


def create_app(detector: Detector) -> FastAPI:
    card = detector.card
    features = detector.features
    commit = card["built"]["commit"]
    score_request = request_model(features)

    app = FastAPI(
        title="RobustNIDS detector",
        version=__version__,
        description=(
            f"{card['description']}. Scores CICFlowMeter flow records "
            f"({len(features)} behavioural features). Local use only: no "
            "authentication. See GET /model for provenance and limitations."
        ),
    )

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/docs")

    @app.get("/health")
    def health() -> Health:
        return Health(status="ok", model=card["name"], commit=commit)

    @app.get("/model")
    def model_card() -> dict:
        return card

    @app.post("/score")
    def score(request: score_request) -> ScoreResponse:
        flows = pd.DataFrame.from_records(
            [flow.__dict__ for flow in request.flows], columns=features
        )
        started = time.perf_counter()
        scored = detector.score(flows)
        elapsed_ms = (time.perf_counter() - started) * 1e3
        return ScoreResponse(
            model=card["name"],
            commit=commit,
            flows=len(scored),
            scoring_ms=elapsed_ms,
            results=scored.to_dict(orient="records"),
        )

    return app
