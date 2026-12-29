import hashlib
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, snapshot_download

from tactex.settings import get_settings

DEFAULT_IGNORE: list[str] = [".cache/**", ".git/**", "*.tmp"]
_CHUNK: int = 1 << 20


@dataclass(frozen=True)
class SyncStatus:
    """Difference between local folder and remote repo (relative posix paths)."""

    only_local: list[str]
    only_remote: list[str]
    modified: list[str]

    @property
    def in_sync(self) -> bool:
        return not (self.only_local or self.only_remote or self.modified)


def _matches(path: str, patterns: list[str]) -> bool:
    """True if `path` matches any glob; a pattern ending in '/' matches a whole folder."""
    for pattern in patterns:
        if pattern.endswith("/"):
            pattern += "*"
        if fnmatch(path, pattern):
            return True
    return False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _git_blob_sha1(path: Path) -> str:
    digest = hashlib.sha1()
    digest.update(b"blob %d\0" % path.stat().st_size)
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


class DatasetHub:
    """Keeps a local dataset folder in sync with a Hugging Face dataset repo.

    Sync is explicit: `pull` goes remote -> local, `push` goes local -> remote.
    Nothing is deleted unless `delete=True`; use `dry_run=True` or `status()` to preview.
    """

    def __init__(
        self,
        repo_id: str | None = None,
        local_dir: str | Path | None = None,
        token: str | None = None,
        revision: str = "main",
        private: bool = True,
    ):
        settings = get_settings()
        resolved_repo: str | None = repo_id or settings.hf_dataset_repo
        if not resolved_repo:
            raise ValueError(
                "No dataset repo given: pass repo_id or set TACTEX_HF_DATASET_REPO."
            )
        self.repo_id: str = resolved_repo
        self.local_dir: Path = Path(local_dir or settings.data_root / "datasets")
        # explicit token > settings; None lets huggingface_hub use HF_TOKEN / cached login
        self.token: str | None = token or (
            settings.hf_token.get_secret_value() if settings.hf_token else None
        )
        self.revision: str = revision
        self.private: bool = private
        self.api: HfApi = HfApi(token=self.token)

    def ensure_repo(self) -> None:
        """Create the remote dataset repo if it does not exist yet."""
        self.api.create_repo(
            repo_id=self.repo_id,
            repo_type="dataset",
            private=self.private,
            exist_ok=True,
        )

    def _ensure_tag_is_free(self, tag: str) -> None:
        """Raise if `tag` already exists, so a published version can't be replaced."""
        refs = self.api.list_repo_refs(repo_id=self.repo_id, repo_type="dataset")
        if tag in {ref.name for ref in refs.tags}:
            raise ValueError(
                f"Tag {tag!r} already exists in {self.repo_id}. Use a new tag."
            )

    @staticmethod
    def _selected(
        path: str, allow_patterns: list[str] | None, ignore_patterns: list[str]
    ) -> bool:
        if allow_patterns and not _matches(path, allow_patterns):
            return False
        return not _matches(path, ignore_patterns)

    def _local_files(self) -> dict[str, Path]:
        if not self.local_dir.is_dir():
            return {}
        return {
            p.relative_to(self.local_dir).as_posix(): p
            for p in self.local_dir.rglob("*")
            if p.is_file()
        }

    def status(
        self,
        allow_patterns: list[str] | None = None,
        ignore_patterns: list[str] | None = None,
    ) -> SyncStatus:
        """Compare the local folder with the remote repo (`.cache/`, `.git/` always ignored)."""
        ignore: list[str] = DEFAULT_IGNORE + (ignore_patterns or [])
        remote: dict[str, Any] = {
            entry.path: entry
            for entry in self.api.list_repo_tree(
                repo_id=self.repo_id,
                repo_type="dataset",
                revision=self.revision,
                recursive=True,
            )
            if hasattr(entry, "size")  # skips folders
            and self._selected(entry.path, allow_patterns, ignore)
        }
        local: dict[str, Path] = {
            rel: path
            for rel, path in self._local_files().items()
            if self._selected(rel, allow_patterns, ignore)
        }
        modified: list[str] = []
        for rel in local.keys() & remote.keys():
            entry, path = remote[rel], local[rel]
            if entry.size != path.stat().st_size:
                modified.append(rel)
            elif entry.lfs is not None:
                if _sha256(path) != entry.lfs.sha256:
                    modified.append(rel)
            elif _git_blob_sha1(path) != entry.blob_id:
                modified.append(rel)
        return SyncStatus(
            only_local=sorted(local.keys() - remote.keys()),
            only_remote=sorted(remote.keys() - local.keys()),
            modified=sorted(modified),
        )

    def pull(
        self,
        allow_patterns: list[str] | None = None,
        ignore_patterns: list[str] | None = None,
        delete: bool = False,
        dry_run: bool = False,
    ) -> SyncStatus:
        """Download remote -> local. With `delete`, remove local files missing on the remote.

        Returns the status computed before the transfer.
        """
        status: SyncStatus = self.status(allow_patterns, ignore_patterns)
        if dry_run:
            return status
        self.local_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=self.repo_id,
            repo_type="dataset",
            local_dir=self.local_dir,
            revision=self.revision,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
            token=self.token,
        )
        if delete:
            for rel in status.only_local:
                (self.local_dir / rel).unlink(missing_ok=True)
            self._prune_empty_dirs()
        return status

    def push(
        self,
        message: str | None = None,
        allow_patterns: list[str] | None = None,
        ignore_patterns: list[str] | None = None,
        delete: bool = False,
        dry_run: bool = False,
        tag: str | None = None,
    ) -> Any:
        """Upload local -> remote in one commit. With `delete`, remove remote files missing locally.

        With `tag`, the uploaded commit is tagged (e.g. "v1.0"). An existing tag is never
        overwritten: the push fails before anything is uploaded.

        Returns the SyncStatus for a dry run, otherwise the commit info.
        """
        if not self.local_dir.is_dir():
            raise FileNotFoundError(f"Local dataset folder not found: {self.local_dir}")
        if not dry_run:
            self.ensure_repo()
        if tag is not None:
            self._ensure_tag_is_free(tag)
        if dry_run:
            return self.status(allow_patterns, ignore_patterns)
        ignore: list[str] = DEFAULT_IGNORE + (ignore_patterns or [])
        delete_patterns: list[str] | None = (
            self.status(allow_patterns, ignore_patterns).only_remote if delete else None
        )
        commit = self.api.upload_folder(
            folder_path=self.local_dir,
            repo_id=self.repo_id,
            repo_type="dataset",
            revision=self.revision,
            commit_message=message or "Update dataset",
            allow_patterns=allow_patterns,
            ignore_patterns=ignore,
            delete_patterns=delete_patterns or None,
        )
        if tag is not None:
            self.api.create_tag(
                repo_id=self.repo_id,
                tag=tag,
                revision=commit.oid,
                repo_type="dataset",
            )
        return commit

    def _prune_empty_dirs(self) -> None:
        for directory in sorted(
            (p for p in self.local_dir.rglob("*") if p.is_dir()),
            key=lambda p: len(p.parts),
            reverse=True,
        ):
            if not any(directory.iterdir()):
                directory.rmdir()
