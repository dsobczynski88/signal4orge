"""Landmine study: how well filing-date features predict a stock finishing in the worst tenth of its quarter.

Run the steps from the repo root, in order:

    uv run python -m research.landmine.prepare
    uv run python -m research.landmine.labels
    uv run python -m research.landmine.size_features
    uv run python -m research.landmine.run_study --stage screen
    uv run python -m research.landmine.run_study --stage confirm

``PROTOCOL.md`` fixes the target, metrics, and go/no-go bars before any model is fit.
"""
