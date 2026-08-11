import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPOSITORY_ROOT / "scripts" / "annotation_stats.py"


class AnnotationStatsTest(unittest.TestCase):
    def test_json_output_only_includes_annotated_source_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "annotated.cpp").write_text(
                "int main() { return 0; }  // 中文注释\n// 第二行\n",
                encoding="utf-8",
            )
            (root / "plain.hpp").write_text("// English only\n", encoding="utf-8")
            (root / "notes.txt").write_text("中文但不是源码\n", encoding="utf-8")

            completed = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--root",
                    str(root),
                    "--format",
                    "json",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

        self.assertEqual(
            json.loads(completed.stdout),
            [
                {
                    "path": "annotated.cpp",
                    "annotated_lines": 2,
                    "total_lines": 2,
                }
            ],
        )

    def test_fail_if_empty_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            completed = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--root",
                    temporary_directory,
                    "--fail-if-empty",
                ],
                check=False,
                capture_output=True,
                text=True,
            )

        self.assertEqual(completed.returncode, 1)


if __name__ == "__main__":
    unittest.main()
