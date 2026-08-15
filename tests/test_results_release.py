from __future__ import annotations

import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from scripts import package_results_release as release


class ResultsReleaseTest(unittest.TestCase):
    def make_source(self, root: Path) -> Path:
        source = root / release.EXPERIMENT_NAME
        (source / "analysis").mkdir(parents=True)
        (source / "raw").mkdir()
        (source / "run_manifest.json").write_text("{}\n")
        (source / "scores.canonical.csv").write_text("run_id,score\n")
        (source / "state.json").write_text("{}\n")
        (source / "analysis/performance_vs_compute.svg").write_text("<svg/>\n")
        (source / "supervisor.pid").write_text("123\n")
        event = {
            "event": "grader_response",
            "payload": {
                "raw": {"output": [{"encrypted_content": "sk-" + "x" * 600}]}
            },
        }
        (source / "raw/attempt.jsonl").write_text(json.dumps(event) + "\n")
        return source

    def test_packages_full_release_and_excludes_pid(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.make_source(root)
            archive, checksum, manifest, audit = release.package(
                source, root / "dist"
            )
            self.assertEqual(audit["openai_encrypted_content_allowlist_matches"], 1)
            self.assertTrue(checksum.is_file())
            self.assertTrue(manifest.is_file())
            with tarfile.open(archive, "r:gz") as packaged:
                names = set(packaged.getnames())
            prefix = release.EXPERIMENT_NAME
            self.assertIn(f"{prefix}/raw/attempt.jsonl", names)
            self.assertIn(f"{prefix}/README.md", names)
            self.assertIn(f"{prefix}/RELEASE_MANIFEST.json", names)
            self.assertNotIn(f"{prefix}/supervisor.pid", names)

    def test_rejects_openai_like_value_outside_allowlisted_field(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.make_source(root)
            (source / "raw/bad.jsonl").write_text(
                json.dumps({"event": "run_started", "token": "sk-" + "x" * 40})
                + "\n"
            )
            with self.assertRaises(release.ReleaseAuditError):
                release.package(source, root / "dist")

    def test_archive_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.make_source(root)
            first, *_ = release.package(source, root / "one")
            second, *_ = release.package(source, root / "two")
            self.assertEqual(release.sha256_path(first), release.sha256_path(second))

    def test_rejects_symlinks_in_result_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.make_source(root)
            (source / "external-link").symlink_to(root / "outside")
            with self.assertRaisesRegex(release.ReleaseAuditError, "symlink"):
                release.package(source, root / "dist")


if __name__ == "__main__":
    unittest.main()
