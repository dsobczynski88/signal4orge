import argparse


def main(argv: list[str] | None = None) -> None:
    """Run ``extract``, ``train``, ``score``, or ``mature``."""
    parser = argparse.ArgumentParser(description="Extract one post quarter, train the champion, or rank fresh names.")
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract", help="Call EDGAR and Yahoo and fill the 39 features for one post quarter.")
    extract.add_argument("--quarter", required=True, help="Post quarter, for example 2026Q3.")
    extract.add_argument("--limit", type=int)
    extract.add_argument("--force", action="store_true")
    commands.add_parser("train", help="Fit the goldmine logistic model on completed quarters and promote the champion if it clears.")
    score = commands.add_parser("score", help="Score fresh live goldmine names with the champion. Does not refit.")
    score.add_argument("--quarter", required=True, help="Post quarter, for example 2026Q3.")
    mature = commands.add_parser("mature", help="Fold a finished raw quarter into derived and rebuild labels and size features.")
    mature.add_argument("--quarter", required=True, help="Post quarter, for example 2026Q3.")
    args = parser.parse_args(argv)
    if args.command == "extract":
        from signal4orge.pipeline.extract_pipeline import ExtractPipeline

        ExtractPipeline().run(args.quarter, limit=args.limit, force=args.force)
        return
    if args.command == "train":
        from signal4orge.pipeline.train_pipeline import TrainPipeline

        TrainPipeline().run()
        return
    if args.command == "mature":
        from signal4orge.pipeline.mature_pipeline import MaturePipeline

        MaturePipeline().run(args.quarter)
        return
    from signal4orge.pipeline.predict_pipeline import PredictPipeline

    PredictPipeline().run(args.quarter)
