from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from src.agents.tools import RepositoryToolError, RepositoryTools


FIXTURE_REPO = Path(__file__).parent / "fixtures/repo"


class RepositoryToolsTest(TestCase):
    def test_read_and_grep_record_files(self) -> None:
        tools = RepositoryTools(FIXTURE_REPO)
        self.assertIn("return 42", tools.read_file("sample.py", 1, 3))
        self.assertIn("answer", tools.grep(r"def answer", "**/*.py"))
        self.assertEqual(tools.files_read, {"sample.py"})

    def test_read_rejects_escape(self) -> None:
        tools = RepositoryTools(FIXTURE_REPO)
        with self.assertRaises(RepositoryToolError):
            tools.read_file("../studybench.jsonl", None, None)

    def test_read_rejects_symlink_escape(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "escape").symlink_to("/etc/passwd")
            tools = RepositoryTools(root)
            with self.assertRaises(RepositoryToolError):
                tools.read_file("escape", None, None)

    def test_read_obeys_context_safe_output_cap(self) -> None:
        tools = RepositoryTools(FIXTURE_REPO, max_output_chars=20)
        output = tools.read_file("sample.py", 1, 3)
        self.assertIn('"truncated": true', output)
