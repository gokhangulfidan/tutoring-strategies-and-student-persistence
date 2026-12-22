import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("prepare")
    stages.add_parser("generate")
    stages.add_parser("review")
    finalize = stages.add_parser("finalize")
    finalize.add_argument("--decisions", type=Path, required=True)
    args = parser.parse_args()
    if args.project_root is not None:
        os.environ["PROJECT_ROOT"] = str(args.project_root.resolve())
    if args.output_dir is not None:
        os.environ["RUN_OUTPUT"] = str(args.output_dir.resolve())
    if args.stage == "prepare":
        import prepare

        prepare.main()
    elif args.stage == "generate":
        import generate

        generate.main()
    elif args.stage == "review":
        import review

        review.export_review()
    elif args.stage == "finalize":
        import review

        review.finalize(args.decisions)


if __name__ == "__main__":
    main()
