from pathlib import Path
from unittest import TestCase

from src.config import ConfigurationError, RunSettings


FIXTURES = Path(__file__).parent / "fixtures"


def settings(**overrides) -> RunSettings:
    values = {
        "dataset_path": FIXTURES / "studybench.jsonl",
        "repository_path": FIXTURES / "repo",
        "output_root": FIXTURES / "results",
        "model": "gemma4:12b-it-qat",
        "grader_model": "gpt-5.6-sol",
        "expected_repository_commit": None,
        "expected_dataset_revision": None,
        "grader_api_key": "test-key",
    }
    values.update(overrides)
    return RunSettings(**values)


class RunSettingsTest(TestCase):
    def test_live_protocol_rejects_openai_as_answerer(self) -> None:
        with self.assertRaisesRegex(ConfigurationError, "frozen answerer"):
            settings(model="gpt-5.6-sol").validate(require_credentials=True)

    def test_live_protocol_rejects_gemma_as_grader(self) -> None:
        with self.assertRaisesRegex(ConfigurationError, "frozen grader"):
            settings(grader_model="gemma4:12b-it-qat").validate(
                require_credentials=True
            )

    def test_ollama_endpoint_must_remain_loopback_only(self) -> None:
        with self.assertRaisesRegex(ConfigurationError, "loopback"):
            settings(ollama_base_url="http://0.0.0.0:11434").validate(
                require_credentials=True
            )

    def test_primary_protocol_rejects_study_time_thinking(self) -> None:
        with self.assertRaisesRegex(ConfigurationError, "later ablation"):
            settings(study_thinking=True).validate(require_credentials=True)

    def test_question_ids_must_be_unique(self) -> None:
        with self.assertRaisesRegex(ConfigurationError, "must be unique"):
            settings(question_ids=("one", "one")).validate(
                require_credentials=True
            )
