# Full raw results data

The complete `studyloop-full-source-grounded-v2-final` result package is kept
out of normal Git history so that source-only clones remain small. A deterministic
archive, sidecar manifest, and SHA-256 checksum are generated with:

```bash
uv run python scripts/package_results_release.py
```

Publication status: the archive is prepared locally and awaiting explicit
authorization to create the GitHub Release
`studyloop-full-source-grounded-v2-final`. This page will receive the final
download link only after the uploaded asset is independently downloaded and its
checksum verified.

Prepared artifact record:

- archive: `studyloop-full-source-grounded-v2-final.tar.gz`
- compressed size: 10,607,298 bytes
- archive members: 699
- included source files: 697, totaling 56,448,607 bytes
- raw JSONL trajectories: 684
- SHA-256:
  `0c1676466df8c70050142e63f3dbec7fb05e0fb5922b04c981548d8a84c32be9`

## Package contents

The archive includes:

- every preserved successful and failed evaluation attempt under `raw/`;
- Gemma's recorded thinking fields;
- the two complete study runs and frozen guides;
- final and recovery checkpoints;
- canonical and working score tables;
- the run manifest and service log; and
- aggregate compute, failure, expertise, and performance-versus-compute files.

The ephemeral `supervisor.pid` is the only file intentionally omitted from the
local result directory. A generated `README.md` and `RELEASE_MANIFEST.json` are
added inside the archive. The manifest records the size and SHA-256 digest of
every included source file.

Recorded `/workspace/StudyLoop/...` paths identify the original run location.
They are preserved for evidentiary integrity and do not imply that the same path
must be used during reproduction.

## Sensitive-data audit

The packaging command fails if it finds:

- private-key material;
- GitHub-token-like values;
- bearer-token-like values;
- local `/home/...` paths;
- `.env`, `agentdocs`, or downloaded `artifacts` paths; or
- an OpenAI-key-like value outside a narrowly reviewed field.

Five broad `sk-...` matches occur inside opaque OpenAI grader
`encrypted_content` values. They are not API keys. The audit allows such a
match only when the JSONL event is `grader_response` and the exact field is an
`encrypted_content` member of `payload.raw.output`, with a matched span of at
least 500 characters; the same pattern anywhere else fails packaging.

The raw logs contain StudyBench questions, completed answers, model responses,
grader responses, and Gemma thinking. They do not serialize `gold_answer`,
`rubric`, or `evidence` fields. Users should nevertheless treat the package as
research data rather than application telemetry.

## Licensing and attribution

StudyBench is distributed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dataset and the
ideas behind this experiment come from *Machine Studying*:

- Jacob Li and collaborators,
  [Machine Studying](https://jacobxli.com/blog/2026/machine-studying/)
- [StudyBench dataset](https://huggingface.co/datasets/jacobli/studybench),
  pinned here at `11e27d7c4e7ac98515ef383fe4bf6700ff6821f2`

The evaluated corpus is the MIT-licensed
[DSPy repository](https://github.com/stanfordnlp/dspy), pinned at
`9cdb0aac28b2a04b064e40697ccd301872cf6a43`. Raw tool observations may include
excerpts from that source. StudyLoop's own source is released under the
repository's [MIT License](../LICENSE).

## Integrity verification

After the release asset is published, download the `.tar.gz` file and its
`.sha256` sidecar into the same directory, then run:

```bash
sha256sum --check studyloop-full-source-grounded-v2-final.tar.gz.sha256
tar -tzf studyloop-full-source-grounded-v2-final.tar.gz >/dev/null
```

Extract to a new directory rather than over an active `results/` tree. The
archive is evidence from the completed experiment, not a checkpoint intended to
resume a new or modified protocol.
