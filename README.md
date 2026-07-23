# StudyLoop

Can an AI agent develop more useful expertise by actively testing and revising its understanding of a codebase, rather than producing a one-pass cheatsheet?

We compare three exam-agnostic studying conditions on the DSPy subset of StudyBench:

1. No studying
2. One-pass cheatsheet
3. Active self-questioning and note revision

All conditions use the same model, repository snapshot, repository tools, evaluation questions, and inference budgets. Studying algorithms cannot access evaluation questions, gold answers, rubrics, evidence, or labels derived from the exam.

## Why this project exists

A simple study guide may help an agent answer questions more cheaply, but passive note generation can miss gaps in understanding. StudyLoop tests whether an agent benefits from actively generating questions, answering them from the source corpus, critiquing its own understanding, and revising a final fixed guide.

## StudyLoop algorithm

```text
survey repository
→ build concept map
→ generate self-questions
→ answer using repository tools
→ critique weak or unsupported understanding
→ revise a fixed study guide
→ freeze guide
→ evaluate on unseen questions
```

## Experimental conditions

### Base

The model answers each question with the repository tools but receives no precomputed study artifact.

### Cheatsheet

The model studies the repository once and writes a fixed guide. The guide is reused for every evaluation question.

### StudyLoop

The model studies the repository through self-questioning, grounded answering, critique, and revision. The final guide is frozen before evaluation.

## Initial scope

- Benchmark: DSPy subset of StudyBench
- Questions: 30
- Model count: 1
- Conditions: 3
- Evaluation budgets: direct, 5 tool iterations, 20 tool iterations
- Final guide length: fixed and equal across Cheatsheet and StudyLoop

## First target

```bash
python -m src.evaluation.run_exam \
  --condition base \
  --question-limit 1 \
  --max-tool-iterations 5
```

That command should:

1. Load one evaluation item.
2. Let the agent answer with repository tools.
3. Save the full trajectory.
4. Grade the answer.
5. Write a machine-readable result.

## Reproducibility goals

Every run should record:

- Git commit
- Dataset version
- DSPy repository commit
- Model name
- Prompt version
- Condition
- Inference budget
- Input and output tokens
- Tool calls
- Files read
- Runtime
- Score
- Random seed when applicable

## Status

Work in progress. The first goal is a clean, end-to-end baseline before implementing the study conditions.
