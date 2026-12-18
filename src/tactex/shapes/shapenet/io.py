import zipfile
from pathlib import Path

from huggingface_hub import snapshot_download
from tqdm.auto import tqdm

from tactex.settings import Settings, get_settings

SHAPENET_REPO_ID = "ShapeNet/ShapeNetCore"


def download(categories: list[str], output_dir: Path) -> list[Path]:
    """Download ShapeNetCore categories archive from Hugging Face."""
    settings: Settings = get_settings()

    if settings.hf_token is None:
        raise ValueError("TACTEX_HF_TOKEN is missing in environment.")
    token = settings.hf_token.get_secret_value()

    output_dir.mkdir(parents=True, exist_ok=True)

    archive_names: list[str] = [f"{category}.zip" for category in categories]
    print(f"Downloading {archive_names} to {output_dir}...")

    snapshot_download(
        repo_id=SHAPENET_REPO_ID,
        repo_type="dataset",
        local_dir=output_dir,
        allow_patterns=archive_names,
        token=token,
    )

    archive_paths: list[Path] = [
        output_dir / archive_name for archive_name in archive_names
    ]
    print(f"Download complete: {archive_paths}")
    return archive_paths


def extract(categories: list[str], archive_dir: Path, output_dir: Path) -> None:
    """Extract downloaded ShapeNetCore category archives."""
    for category in categories:
        archive_path: Path = archive_dir / f"{category}.zip"
        if not archive_path.exists():
            raise FileNotFoundError(f"Archive {archive_path} does not exist.")

        print(f"Extracting {archive_path}...")
        output_dir.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(archive_path, "r") as zip_ref:
            members = zip_ref.infolist()
            for member in tqdm(
                members,
                desc=f"Extracting {category}.zip",
                unit="file",
                leave=False,
            ):
                zip_ref.extract(member, output_dir)
        print(f"Extraction complete: {output_dir}")


if __name__ == "__main__":
    categories: list[str] = ["02691156", "03928116"]
    archive_dir: Path = get_settings().data_root / "raw" / "shapenet"
    output_dir: Path = get_settings().data_root / "extracted" / "shapenet"
    extract(categories, archive_dir, output_dir)
