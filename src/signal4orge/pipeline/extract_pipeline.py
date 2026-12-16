class ExtractPipeline:
    """Call EDGAR and Yahoo for one post quarter and write that quarter's files."""

    def run(self, quarter: str, *, limit: int | None = None, force: bool = False) -> None:
        """Fetch the quarter into ``data/raw/<quarter>/``, including the nowcast feature panel.

        This runner does not train, score, mature, or call the read API.
        """
        from signal4orge.extract.run import extract_quarter

        extract_quarter(quarter, limit=limit, force=force)
