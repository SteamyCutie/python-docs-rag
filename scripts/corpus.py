"""Export a bounded snapshot of public CPython standard-library docstrings."""
import importlib
import inspect
import json
import platform
from pathlib import Path

MODULES = {
    "shutil": "copy copy2 copyfile copyfileobj copymode copystat copytree disk_usage move rmtree which make_archive unpack_archive get_archive_formats get_unpack_formats ignore_patterns get_terminal_size chown",
    "pathlib": "Path.absolute Path.resolve Path.expanduser Path.iterdir Path.glob Path.rglob Path.mkdir Path.unlink Path.rmdir Path.symlink_to Path.hardlink_to Path.readlink Path.samefile Path.rename Path.replace Path.touch Path.read_bytes Path.read_text Path.write_text Path.write_bytes Path.is_symlink Path.is_mount PurePath.relative_to PurePath.with_suffix PurePath.match",
    "tempfile": "mkdtemp mkstemp TemporaryDirectory NamedTemporaryFile SpooledTemporaryFile gettempdir gettempprefix",
    "zipfile": "is_zipfile ZipFile.namelist ZipFile.infolist ZipFile.testzip ZipFile.getinfo ZipFile.open ZipFile.write ZipFile.writestr ZipFile.extractall ZipFile.setpassword ZipFile.close ZipFile.mkdir",
    "tarfile": "is_tarfile TarFile.getmembers TarFile.getnames TarFile.getmember TarFile.extractfile TarFile.add TarFile.addfile TarFile.list TarFile.extractall TarFile.next",
}


def main():
    records = []
    for module, names in MODULES.items():
        for name in names.split():
            obj = importlib.import_module(module)
            for part in name.split("."):
                obj = getattr(obj, part)
            text = inspect.getdoc(obj)
            if not text:
                raise ValueError(name)
            records.append({"source": module, "section": name, "text": text,
                            "url": f"https://docs.python.org/3.12/library/{module}.html#{module}.{name}"})
    target = Path("corpus/docs.jsonl")
    target.parent.mkdir(exist_ok=True)
    target.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    print(platform.python_version(), len(records))


if __name__ == "__main__":
    main()
