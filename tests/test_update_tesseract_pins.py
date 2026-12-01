"""scripts/update_tesseract_pins.py --check: the weekly guard that a newer
pdf-mcp-tesseract release (usually a Tesseract security rebuild) does not
sit published but unpinned."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import update_tesseract_pins as utp  # noqa: E402


def _pins(tmp_path: Path, tag: str) -> Path:
    path = tmp_path / "pins.json"
    path.write_text(json.dumps({"tag": tag, "assets": {}}), encoding="utf-8")
    return path


def _latest(tag: str):
    return lambda url: json.dumps({"tag_name": tag}).encode()


def test_pinned_to_latest_passes(tmp_path):
    code, message = utp.check_latest(
        _latest("tesseract-5.5.5-pdfmcp1"), _pins(tmp_path, "tesseract-5.5.5-pdfmcp1")
    )
    assert code == 0, message


def test_behind_the_latest_release_fails_with_the_fix_command(tmp_path):
    code, message = utp.check_latest(
        _latest("tesseract-5.5.6-pdfmcp1"), _pins(tmp_path, "tesseract-5.5.5-pdfmcp1")
    )
    assert code == 1
    assert "update_tesseract_pins.py tesseract-5.5.6-pdfmcp1" in message


@pytest.mark.parametrize("failure", [OSError("offline"), ValueError("not json")])
def test_a_check_that_cannot_run_is_a_setup_error_not_a_pass(tmp_path, failure):
    def get(url):
        raise failure

    code, _ = utp.check_latest(get, _pins(tmp_path, "tesseract-5.5.5-pdfmcp1"))
    assert code == 2


def test_the_committed_pin_file_is_readable():
    code, _ = utp.check_latest(_latest("x"), utp.PINS_PATH)
    assert code in (0, 1)
