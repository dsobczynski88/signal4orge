"""Read routes for health, goldmine scores, and saved Analyze notes.

``GET /health`` answers without a database session. Score and Analyze routes
read files under ``data/goldmine/``. No route calls a job runner.
"""

from app.routes.analyze import note_for_ticker, notes_for_quarter
from app.routes.health import health
from app.routes.scores import score_for_ticker, scores_for_quarter

__all__ = ["health", "note_for_ticker", "notes_for_quarter", "score_for_ticker", "scores_for_quarter"]
