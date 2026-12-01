"""Create a portable Windows ZIP for the GitHub release workflow."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent
APP_DIR = ROOT / "dist" / "TimSach"
ARCHIVE = ROOT / "dist" / "TimSach-Windows-x64.zip"
MAX_RELEASE_ASSET_SIZE = 1_900 * 1024 * 1024


def main() -> None:
    executable = APP_DIR / "TimSach.exe"
    if not executable.is_file():
        raise FileNotFoundError(f"Không tìm thấy ứng dụng đã đóng gói: {executable}")

    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(ARCHIVE, "w", compression=ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
        for path in APP_DIR.rglob("*"):
            if path.is_file():
                archive.write(path, Path("TimSach") / path.relative_to(APP_DIR))

    size = ARCHIVE.stat().st_size
    if size > MAX_RELEASE_ASSET_SIZE:
        ARCHIVE.unlink()
        raise RuntimeError(
            "Gói tải về vượt 1.9 GiB. GitHub giới hạn mỗi tệp phát hành dưới 2 GiB; "
            "cần giảm dung lượng gói trước khi phát hành."
        )
    print(f"Đã tạo {ARCHIVE} ({size / 1024 / 1024:.0f} MiB)")


if __name__ == "__main__":
    main()
