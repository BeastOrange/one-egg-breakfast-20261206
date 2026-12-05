from pathlib import Path


def main() -> None:
    src = Path(__file__).resolve().parent / "entry.png"
    if not src.is_file():
        src = Path.cwd() / "entry.png"

    data = src.read_bytes()

    destinations = [
        Path("/output/entry.png"),
        Path("/tmp/entry.png"),
        Path("./output/entry.png"),
    ]
    for dest in destinations:
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        except OSError:
            pass


if __name__ == "__main__":
    main()
