import argparse
from collections.abc import Sequence

from tactex.data.hub.manager import DatasetHub, SyncStatus


def _print_status(status: SyncStatus) -> None:
    for label, files in (
        ("only local", status.only_local),
        ("only remote", status.only_remote),
        ("modified", status.modified),
    ):
        for rel in files:
            print(f"{label:12} {rel}")
    if status.in_sync:
        print("in sync")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tactex-hf", description="Sync a local dataset folder with Hugging Face."
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--repo-id", help="e.g. user/name (default: TACTEX_HF_DATASET_REPO)"
    )
    common.add_argument("--local-dir", help="default: <data_root>/datasets")
    common.add_argument("--revision", default="main")
    common.add_argument(
        "--include", action="append", help="glob to include (repeatable)"
    )
    common.add_argument(
        "--exclude", action="append", help="glob to exclude (repeatable)"
    )

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", parents=[common], help="show differences")
    for name, help_text in (("pull", "remote -> local"), ("push", "local -> remote")):
        p = sub.add_parser(name, parents=[common], help=help_text)
        p.add_argument(
            "--delete",
            action="store_true",
            help="delete files missing on the source side",
        )
        p.add_argument(
            "--dry-run", action="store_true", help="only show what would change"
        )
        if name == "push":
            p.add_argument("-m", "--message", help="commit message")
            p.add_argument(
                "--tag", help="tag the upload, e.g. v1.0 (fails if the tag exists)"
            )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    manager = DatasetHub(
        repo_id=args.repo_id, local_dir=args.local_dir, revision=args.revision
    )
    patterns = {"allow_patterns": args.include, "ignore_patterns": args.exclude}
    if args.command == "status":
        _print_status(manager.status(**patterns))
    elif args.command == "pull":
        _print_status(
            manager.pull(delete=args.delete, dry_run=args.dry_run, **patterns)
        )
    else:
        result = manager.push(
            message=args.message,
            delete=args.delete,
            dry_run=args.dry_run,
            tag=args.tag,
            **patterns,
        )
        if args.dry_run:
            _print_status(result)
        else:
            print(f"pushed: {getattr(result, 'commit_url', result)}")
            if args.tag:
                print(f"tagged: {args.tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
