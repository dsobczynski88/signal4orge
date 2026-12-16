"""The extract command passes the quarter through and does not call EDGAR."""

from signal4orge import main


def test_extract_command_passes_quarter_limit_and_force(monkeypatch):
    seen = {}

    def fake_run(self, quarter, *, limit=None, force=False):
        seen["quarter"] = quarter
        seen["limit"] = limit
        seen["force"] = force

    monkeypatch.setattr("signal4orge.pipeline.extract_pipeline.ExtractPipeline.run", fake_run)
    main(["extract", "--quarter", "2026Q3", "--limit", "1", "--force"])
    assert seen == {"quarter": "2026Q3", "limit": 1, "force": True}
