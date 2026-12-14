import argparse


def main(argv: list[str] | None = None) -> None:
    """Run ``train`` or ``score``. ``train`` fits and may promote a champion. ``score`` ranks Q3 2026."""
    parser = argparse.ArgumentParser(description="Train the champion, or rank fresh Q3 2026 names with it.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train", help="Fit on completed quarters before Q3 2026 and promote the champion if it clears.")
    commands.add_parser("score", help="Score fresh Q3 2026 names with the champion. Does not refit.")
    args = parser.parse_args(argv)
    if args.command == "train":
        from signal4orge.pipeline.train_pipeline import TrainPipeline

        TrainPipeline().run()
        return
    from signal4orge.pipeline.predict_pipeline import PredictPipeline

    PredictPipeline().run()
