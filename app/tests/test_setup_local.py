import json
import zipfile

import pytest

from toddler_segmenter import setup_local

MANIFEST = {
    "format": "test",
    "folds": [{"name": "fold_01", "harnet5": {"file": "fold_01/harnet5.pt"}, "mstcnpp": {"file": "fold_01/mstcnpp.pt"}},
              {"name": "fold_02", "harnet5": {"file": "fold_02/harnet5.pt"}, "mstcnpp": {"file": "fold_02/mstcnpp.pt"}}],
    "monoselfpab": {"file": "monoselfpab.pt"},
}
FILES = {
    "manifest.json": json.dumps(MANIFEST),
    "monoselfpab.pt": "m",
    "fold_01/harnet5.pt": "h1",
    "fold_01/mstcnpp.pt": "t1",
    "fold_02/harnet5.pt": "h2",
    "fold_02/mstcnpp.pt": "t2",
    "README_WEIGHTS.txt": "not unpacked",
}
QUIET = lambda _: None  # noqa: E731


def write_parts(folder, parts):
    names = sorted(FILES)
    for index in range(parts):
        with zipfile.ZipFile(folder / f"toddler-ar-weights-test-part{index + 1}-of-{parts}.zip", "w") as archive:
            for name in names[index::parts]:
                archive.writestr(name, FILES[name])


def test_unpacks_all_parts_once(tmp_path):
    write_parts(tmp_path, 3)
    assert setup_local.unpack_weight_archives(tmp_path, log=QUIET)
    assert (tmp_path / "fold_02" / "harnet5.pt").read_text() == "h2"
    assert not (tmp_path / "README_WEIGHTS.txt").exists()
    assert setup_local.missing_weight_files(tmp_path) == []
    (tmp_path / "monoselfpab.pt").write_text("kept")
    assert setup_local.unpack_weight_archives(tmp_path, log=QUIET)
    assert (tmp_path / "monoselfpab.pt").read_text() == "kept"  # nothing is unpacked a second time


def test_unpacked_by_hand_and_archives_deleted(tmp_path):
    for name, text in FILES.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    assert setup_local.unpack_weight_archives(tmp_path, log=QUIET)


def test_partly_unpacked_by_hand_is_completed(tmp_path):
    write_parts(tmp_path, 3)
    for name in ("manifest.json", "monoselfpab.pt"):  # as if only the first part had been unzipped
        (tmp_path / name).write_text(FILES[name])
    assert len(setup_local.missing_weight_files(tmp_path)) == 4
    assert setup_local.unpack_weight_archives(tmp_path, log=QUIET)
    assert setup_local.missing_weight_files(tmp_path) == []


def test_partly_unpacked_without_archives_is_reported(tmp_path):
    (tmp_path / "manifest.json").write_text(FILES["manifest.json"])
    (tmp_path / "monoselfpab.pt").write_text("m")
    messages = []
    assert not setup_local.unpack_weight_archives(tmp_path, log=messages.append)
    assert "4 of the files" in messages[0]


def test_folder_one_level_too_deep_is_reported(tmp_path):
    (tmp_path / "unzipped").mkdir()
    (tmp_path / "unzipped" / "manifest.json").write_text(FILES["manifest.json"])
    messages = []
    assert not setup_local.unpack_weight_archives(tmp_path, log=messages.append)
    assert "too deep" in messages[0]


def test_missing_part_is_reported(tmp_path):
    write_parts(tmp_path, 3)
    (tmp_path / "toddler-ar-weights-test-part2-of-3.zip").unlink()
    messages = []
    assert not setup_local.unpack_weight_archives(tmp_path, log=messages.append)
    assert "[2]" in messages[0]
    assert not (tmp_path / "manifest.json").exists()


def test_single_archive(tmp_path):
    with zipfile.ZipFile(tmp_path / "toddler-ar-weights-v1.zip", "w") as archive:
        for name, text in FILES.items():
            archive.writestr(name, text)
    assert setup_local.unpack_weight_archives(tmp_path, log=QUIET)
    assert setup_local.missing_weight_files(tmp_path) == []


def test_unsafe_path_is_refused(tmp_path):
    with zipfile.ZipFile(tmp_path / "bad.zip", "w") as archive:
        archive.writestr("../outside.txt", "x")
        archive.writestr("manifest.json", "{}")
    with pytest.raises(ValueError):
        setup_local.unpack_weight_archives(tmp_path, log=QUIET)
    assert not (tmp_path.parent / "outside.txt").exists()


def test_no_weights(tmp_path):
    assert setup_local.missing_weight_files(tmp_path) is None
    assert not setup_local.unpack_weight_archives(tmp_path, log=QUIET)
