"""FastAPI entry for the goldmine read API.

The application binds:

- ``GET /health``
- ``GET /goldmine/scores?quarter=2026Q4``
- ``GET /goldmine/scores/{ticker}?quarter=2026Q4``
- ``GET /goldmine/analyze?quarter=2026Q4``
- ``GET /goldmine/analyze/{ticker}?quarter=2026Q4``
- ``POST /goldmine/analyze``

Score and note routes read saved files. No route scores, trains, or starts the
daily job. ``POST /goldmine/analyze`` writes a note the first time, then returns
the saved note.
"""

from dataclasses import asdict

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.routes.analyze import note_for_ticker, notes_for_quarter
from app.routes.health import health
from app.routes.scores import score_for_ticker, scores_for_quarter
from signal4orge.analyze_notes import analyze_goldmine_saved
from signal4orge.exceptions import Signal4orgeError


class AnalyzeRequest(BaseModel):
    """Ticker and nowcast quarter for one Analyze call."""

    ticker: str
    quarter: str


def create_app() -> FastAPI:
    """Build the read API. Bind the process to localhost."""
    api = FastAPI(title="signal4orge goldmine")

    @api.get("/health")
    def health_route() -> dict[str, str]:
        return health()

    @api.get("/goldmine/scores")
    def scores_route(quarter: str = Query(..., description="Nowcast quarter, for example 2026Q4")) -> list[dict]:
        try:
            return [asdict(row) for row in scores_for_quarter(quarter)]
        except (FileNotFoundError, Signal4orgeError):
            raise HTTPException(status_code=404, detail="No saved scores for that quarter.") from None

    @api.get("/goldmine/scores/{ticker}")
    def ticker_score_route(
        ticker: str,
        quarter: str = Query(..., description="Nowcast quarter, for example 2026Q4"),
    ) -> dict:
        try:
            return asdict(score_for_ticker(ticker, quarter))
        except (FileNotFoundError, KeyError, Signal4orgeError):
            raise HTTPException(status_code=404, detail="No saved score for that ticker and quarter.") from None

    @api.get("/goldmine/analyze")
    def notes_route(quarter: str = Query(..., description="Nowcast quarter, for example 2026Q4")) -> list[dict]:
        try:
            return [asdict(row) for row in notes_for_quarter(quarter)]
        except (FileNotFoundError, Signal4orgeError):
            raise HTTPException(status_code=404, detail="No saved Analyze notes for that quarter.") from None

    @api.get("/goldmine/analyze/{ticker}")
    def ticker_note_route(
        ticker: str,
        quarter: str = Query(..., description="Nowcast quarter, for example 2026Q4"),
    ) -> dict:
        try:
            return asdict(note_for_ticker(ticker, quarter))
        except (FileNotFoundError, KeyError, Signal4orgeError):
            raise HTTPException(status_code=404, detail="No saved Analyze note for that ticker and quarter.") from None

    @api.post("/goldmine/analyze")
    def analyze_route(body: AnalyzeRequest) -> JSONResponse:
        status, payload = analyze_goldmine_saved(body.model_dump())
        return JSONResponse(status_code=status, content=payload)

    return api


app = create_app()
