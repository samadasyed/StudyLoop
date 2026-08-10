# Source-grounded treatment v2 protocol

Status: preregistered implementation gate for the full 30-question experiment.

The v1 joint pilot completed mechanically but did not establish a meaningful
study manipulation: both successful study runs used one broad repository glob
and no explicit source-file reads. Those v1 guides and evaluation trajectories
remain historical engineering artifacts and are excluded from the full run.

Version 2 changes only treatment fidelity. It does not use StudyBench questions,
answers, rubrics, evidence, topics, or pilot scores to select prompt content.
The model, repository, dataset, grader, context, temperature, seed, tool set,
20-call study ceiling, 2,048-token guide cap, and evaluation protocol remain
unchanged.

Both Cheatsheet and StudyLoop must satisfy the same mechanical manipulation:

1. Make successful `read_file` calls for at least six distinct repository paths.
   Glob results and files scanned incidentally by grep do not qualify.
2. Cite at least four of those explicitly read paths as exact slash-separated
   repository-relative strings in the final frozen guide.
3. Fail before freezing the guide if either requirement is unmet. Preserve the
   raw study trajectory and failure record.

If a model emits its normal readiness signal before meeting the explicit-read
minimum, the harness gives one fixed, condition-neutral reminder to continue
with a new `read_file` action. A repeated premature readiness signal fails the
attempt. This reminder consumes generation compute but no repository tool call;
all resulting tokens and recovery metadata are retained.

StudyLoop retains its fixed stage budgets (5 survey, 12 grounded answers,
3 critique) and tool-free concept-map, self-question, and revision stages.
Cheatsheet remains a single one-pass session. The prompts tell each method how
to reserve its existing budget for the shared evidence requirement without
adding repository access.

For StudyLoop, the grounded-answer readiness check excludes paths already read
during survey. This makes the two survey reads plus four grounded-answer reads
six globally distinct sources rather than merely six stage-local operations.

The validation pilot is repository-only: generate one guide per method in an
isolated v2 namespace, verify hashes and provenance, mechanically audit the two
requirements above, and inspect that cited paths exist in the pinned DSPy
checkout. It must not load StudyBench or make an OpenAI grading call. Passing
this pilot validates manipulation and execution, not guide quality or expected
benchmark performance.

After a passing pilot, the exact two frozen guides are reused unchanged across
all applicable full-run cells. The full design is:

```text
30 questions x 3 study methods x 3 tool budgets x 2 evaluation-thinking modes
= 540 evaluation trajectories
```

The full run uses a new output namespace and never imports v1 scores or raw
trajectories.
