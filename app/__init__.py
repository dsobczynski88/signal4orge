"""Read API for saved goldmine scores and Analyze notes.

A request reads files under ``data/goldmine/``. It does not score, train, or
call a job runner. ``POST /goldmine/analyze`` writes a note the first time.
"""

from app.main import create_app
from app.routes.analyze import note_for_ticker, notes_for_quarter
from app.routes.health import health
from app.routes.scores import score_for_ticker, scores_for_quarter
from app.schemas import AnalyzeNote, Score, TickerScore

__all__ = [
    "AnalyzeNote",
    "Score",
    "TickerScore",
    "create_app",
    "health",
    "note_for_ticker",
    "notes_for_quarter",
    "score_for_ticker",
    "scores_for_quarter",
]
