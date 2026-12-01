from pathlib import Path
import subprocess
import hashlib


def run_command(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(command, check=True, capture_output=True, text=True)


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    file_path = Path(path)
    with file_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configure_local_remote(remote_name: str = "localstore", remote_path: str = "dvc_storage") -> None:
    """Initialize DVC when possible and configure local object storage."""
    if not Path(".dvc").exists():
        run_command(["dvc", "init", "-q"])
    run_command(["dvc", "remote", "add", "-d", remote_name, remote_path])
