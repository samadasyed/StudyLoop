# Can an AI Agent Study a Codebase?

## What I learned from a 540-cell experiment with Gemma, DSPy, and StudyBench

I wanted to test a simple idea: before asking an AI agent to work in an unfamiliar
codebase, is it useful to make the agent *study* first?

The question was motivated by
[*Machine Studying*](https://jacobxli.com/blog/2026/machine-studying/) and its
StudyBench benchmark: can agents acquire useful expertise from a corpus before
they know exactly how that knowledge will be tested?

Not retrieve a relevant file after seeing the task. Not fine-tune its weights. I
mean something closer to how a person might prepare: survey the repository, build
a mental model, ask itself what it does not understand, check those answers
against the source, and revise its notes.

I built StudyLoop to compare that process with two alternatives:

1. **Base:** answer without a prewritten study guide.
2. **Cheatsheet:** inspect the repository once and write a conventional guide.
3. **StudyLoop:** survey, map the concepts, generate self-questions, answer them
   from source, critique the answers, and revise a final guide.

Then I evaluated all three methods on 30 questions about the DSPy codebase, at
three repository-search budgets, with model thinking both disabled and enabled.
That produced a preregistered grid of 540 evaluation cells.

The short version is this:

> StudyLoop finished with the highest aggregate score, but not by enough—or
> consistently enough—to claim that active studying won. The stronger result was
> an interaction: a study guide helped most when evaluation-time reasoning was
> constrained, while thinking plus repository search made the no-guide Base
> condition surprisingly competitive.

That is less dramatic than “the agent learned how to learn.” It is also a much
more useful result.

## What “studying” meant in this experiment

The study phase never saw the benchmark questions, gold answers, rubrics,
evidence, or derived topic labels. It could access only a pinned snapshot of the
DSPy repository through three confined tools: file globbing, text search, and
file reading.

Both study methods used the same local model, repository, context limit, tool
set, and 20-call ceiling. Each produced one guide before evaluation. That guide
was hashed, frozen, and reused unchanged for every question, search budget, and
thinking mode in its condition.

StudyLoop was not weight training, and the agent did not retain memory between
questions. In this experiment, “learning” means producing a reusable external
artifact that improves later answers.

The answerer was `gemma4:12b-it-qat`, served locally through Ollama. Gemma did all
studying, repository searching, and answering. A separate `gpt-5.6-sol` grader
saw only the completed answer and the StudyBench grading material. It never saw
the study condition or Gemma's private thinking trace.

The full factorial design was:

```text
30 questions
× 3 study methods
× 3 evaluation tool budgets (Direct, Search-5, Search-20)
× 2 evaluation-thinking modes (Off, On)
= 540 planned evaluation cells
```

The answer temperature was zero, the seed was fixed at 42, and the model,
dataset, repository, prompts, and grader were pinned by revision or hash.

## Why there was a second version of the study treatment

An earlier five-question pilot taught me an embarrassing but important lesson:
stage completion is not the same as treatment fidelity.

The original Cheatsheet and StudyLoop runs both returned plausible-looking
guides, but each had made one broad repository listing and no explicit source
file reads. StudyLoop had executed the *shape* of the process without doing the
grounded studying the process was supposed to represent.

I did not quietly regenerate those guides or reinterpret the pilot. I preserved
it as a failed manipulation and created a new, versioned treatment. In version
2, both study methods had to successfully read at least six distinct repository
files and cite at least four of those paths in the final guide. The run failed
before guide freezing if it did not meet that floor.

Both final guides passed. Each explicitly read six distinct source files. The
Cheatsheet used 7 repository calls and took 32.2 seconds to create. StudyLoop
used 14 calls and took 90.1 seconds, along with several intermediate generation
stages. Interestingly, StudyLoop's final guide was shorter: 762 generated tokens
versus 849 for the Cheatsheet.

## The headline results

Of the 540 planned cells, 525 completed with a valid answer and grade. Exactly
175 completed cells remained in each study condition.

On the lenient 0–100 rubric score, aggregated across all search and thinking
settings, the means were:

| Study method | Completed cells | Mean lenient score | Mean strict score | Strict successes |
| --- | ---: | ---: | ---: | ---: |
| Base | 175 | 12.8 | 2.07 | 4 |
| Cheatsheet | 175 | 13.4 | 1.00 | 2 |
| **StudyLoop** | **175** | **15.3** | **2.44** | **5** |

StudyLoop's raw aggregate advantage was 2.5 points over Base and 1.9 points over
Cheatsheet. In a paired, question-clustered summary across matching evaluation
settings, the StudyLoop-minus-Base difference was 2.8 points with a bootstrap
95% interval from -0.2 to 6.0. The StudyLoop-minus-Cheatsheet difference was 1.6
points with an interval from -2.6 to 5.5.

Both intervals include zero. The responsible reading is therefore “StudyLoop
finished slightly ahead,” not “StudyLoop proved superior.”

## The aggregate hides the interesting part

The condition means changed substantially depending on whether Gemma could
search the repository and whether evaluation-time thinking was enabled.

The table below shows mean lenient score. Bold marks the highest observed mean
within each evaluation setting.

| Evaluation setting | Base | Cheatsheet | StudyLoop |
| --- | ---: | ---: | ---: |
| Direct, thinking off | 5.9 | **9.4** | 8.9 |
| Direct, thinking on | 6.4 | 6.8 | **8.4** |
| Search-5, thinking off | 5.6 | **18.6** | 15.1 |
| Search-5, thinking on | **18.4** | 11.0 | 18.3 |
| Search-20, thinking off | 11.9 | **16.8** | 15.6 |
| Search-20, thinking on | **30.3** | 18.5 | 26.5 |

Three patterns stand out.

First, **the one-pass Cheatsheet was strongest whenever thinking was off**. Its
lead was largest at Search-5, where it scored 18.6 compared with StudyLoop's
15.1 and Base's 5.6. On paired questions, Cheatsheet beat Base by 13.0 points in
that cell, with a bootstrap interval from 4.4 to 23.6.

Second, **evaluation-time thinking changed the Base condition much more than the
study conditions**. For Base, turning thinking on added 12.8 paired points at
Search-5 and 18.0 at Search-20. It changed the Direct result by only 0.5 points.
Thinking did not consistently help Cheatsheet or StudyLoop.

Third, **more search was not automatically better**. Search-20 plus thinking
produced the highest cell means, but it also consumed far more compute and
accounted for most failures. Without thinking, Cheatsheet and StudyLoop were
roughly flat between Search-5 and Search-20.

One possible interpretation is that a frozen guide is most useful as a cheap
orientation layer. Once an agent has both deeper search and substantial
evaluation-time reasoning, it can reconstruct relevant knowledge directly from
source, reducing the guide's advantage. Another possibility is anchoring: a
generic guide may focus later reasoning on its own broad framing even when the
question needs a precise API detail it omitted.

Those are hypotheses generated by the pattern, not conclusions established by
this experiment.

## The strict score exposed how hard the task was

The grader produced two scores:

- **Lenient:** sum the weights of the rubric claims the answer satisfied.
- **Strict:** keep that score only if every core claim was satisfied; otherwise
  return zero.

Only 11 of 525 completed answers earned a nonzero strict score. Put differently,
514 answers—97.9% of completed trajectories—missed at least one core claim.

This floor matters. The model often recovered relevant concepts and partial API
details, but precise code synthesis remained difficult. A method can improve
partial rubric coverage without making the final answer fully correct. The
lenient score can detect that movement; the strict score reminds us not to
confuse partial progress with a reliable solution.

## Compute changed the story

The 525 successful trajectories processed 25.1 million cumulative input tokens
and generated 2.1 million output tokens. Their recorded runtimes summed to 9.65
hours. The entire sequential experiment ran for about 15 hours and 40 minutes
on one Runpod RTX 5090; failed attempts, retries, grading, checkpointing, and
other orchestration account for the gap between recorded successful-run time
and wall time.

At the most expensive setting—Search-20 with thinking enabled—the average
successful trajectory looked like this:

| Study method | Mean runtime | Mean input + output tokens | Mean lenient score |
| --- | ---: | ---: | ---: |
| Base | 196 s | 204,553 | 30.3 |
| Cheatsheet | 229 s | 277,544 | 18.5 |
| StudyLoop | 196 s | 206,251 | 26.5 |

So the highest-compute Cheatsheet cell used the most tokens and time while
scoring lowest of the three. Nominal tool-call limits were not a sufficient
measure of compute; actual context accumulation and generation mattered.

Guide creation also had a one-time cost. Compared with Cheatsheet, StudyLoop
used about 1.9 times as many cumulative study input tokens, four times as many
study output tokens, twice as many repository calls, and 2.8 times the runtime.
Because one guide was amortized over many evaluation cells, that preparation
cost was small relative to the full run—but it would matter for one-off tasks.

## Fifteen cells failed—and they were not random

The final completion rate was 97.2%: 525 successful cells and 15 failures after
bounded retries.

The failures were balanced by study condition—five each for Base, Cheatsheet,
and StudyLoop—but concentrated by compute budget:

- 12 failures occurred at Search-20.
- 3 occurred at Search-5.
- No Direct cell failed.

Eight failed cells had thinking disabled and seven had it enabled. The retained
trajectories show protocol-level model-output failures: inconsistent final
action fields, no visible answer after the allowed recovery, or invalid JSON
actions. A grading-credit interruption also created many transient failed
attempts during the run. Once credits were restored, the checkpointed supervisor
resumed without repeating completed cells; the credit interruption did not
account for the final 15 missing cells.

The missingness is therefore not safely treated as random. High-search cells
had more opportunities to hit the model's structured-action edge cases. The
per-cell result table reports the observed sample size, which ranges from 27 to
30, rather than pretending every cell completed.

## What I think the experiment says

The experiment did not validate the clean story I started with. Active
self-questioning and revision did not clearly dominate a one-pass guide. It
produced the highest aggregate mean, but the estimated advantage was small,
uncertain, and dependent on the evaluation setting.

The findings I am more comfortable carrying forward are:

1. **A grounded guide can help when later reasoning is constrained.** Both guide
   conditions substantially beat Base at Search-5 with thinking off.
2. **A structured study process is not automatically a better artifact.** More
   intermediate work and more study compute did not translate into a decisive
   benchmark advantage over a simple Cheatsheet.
3. **Search and reasoning can substitute for preparation.** With thinking on,
   Base caught or passed both guide conditions at Search-5 and Search-20.
4. **Treatment validation must examine behavior, not just outputs.** The v1
   pilot's plausible guides hid the fact that the model had not read source.
5. **Reliability is part of the compute curve.** The largest tool budget raised
   peak scores, but also produced 80% of the final failures.

## What this experiment cannot establish

There are several reasons not to generalize the ranking too far.

- It used one answer model, one repository, and the 30-question DSPy subset of
  one benchmark.
- Each study method produced only one frozen guide. This design measures the
  usefulness of those reproducible artifacts, but it does not estimate how much
  guide quality varies across random seeds or repeated study runs.
- The model and harness used a strict structured-action protocol. Some failures
  reflect that interface rather than lack of repository knowledge.
- Fifteen cells were missing, disproportionately at Search-20.
- The overall condition comparison averages across settings with visibly
  different interactions. It should not be read as a universal treatment
  effect.
- The strict metric had a severe floor, while the lenient metric rewards partial
  rubric coverage. Neither alone captures every notion of a useful coding
  answer.
- Bootstrap intervals quantify variation over these 30 questions; they do not
  turn one repository and one model into a population of repositories and
  models.

## The next experiment I would run

The next version should treat guide generation itself as a sampled process. I
would generate multiple independent Cheatsheet and StudyLoop artifacts, freeze
each one, and evaluate them against the same paired questions. That would tell
us whether StudyLoop reliably produces better guides or whether this run simply
sampled one good StudyLoop artifact and one weaker Cheatsheet.

I would also preregister one primary low-compute comparison—probably Search-5
with thinking off—and treat the rest of the factorial grid as interaction and
efficiency analysis. Finally, I would repeat the experiment on another codebase
and with another answer model before making a broader claim about agent learning.
Studying-OpenClaw is an especially useful next domain because its post-cutoff
repository makes stale pretraining familiarity less plausible than it is for
DSPy.

A stronger follow-up would measure the performance-versus-generation-compute
curve directly and calculate the weighted Expertise metric proposed by *Machine
Studying*. Repeating that calculation at several preparation budgets would also
measure whether additional study compute efficiently moves the downstream
curve, rather than treating the six settings in this experiment as a proxy for
expertise.

For now, the practical takeaway is simpler:

> If an agent will have little reasoning time later, giving it a grounded map of
> the codebase can help. If it can search deeply and reason at evaluation time,
> direct access to source may matter more than an elaborate pre-study ritual.

That is not the result I designed StudyLoop to guarantee. It is the result the
experiment produced.

## Reproducibility record

The final run used:

- Experiment: `studyloop-full-source-grounded-v2-final`
- Harness commit: `6435f65e381e1d5ffe5877a8147738596417967f`
- DSPy repository commit: `9cdb0aac28b2a04b064e40697ccd301872cf6a43`
- StudyBench revision: `11e27d7c4e7ac98515ef383fe4bf6700ff6821f2`
- Answer model: `gemma4:12b-it-qat`
- Answer-model digest:
  `38044be4f923e5a55264ed7df4eaac2676651a905f735197c504045140c02bd3`
- Grader: `gpt-5.6-sol`, high reasoning
- Context: 32,768 tokens
- Temperature: 0
- Seed: 42
- Run window: 2026-08-11 20:51 UTC to 2026-08-12 12:31 UTC
- Final status: 525 completed, 15 failed

The exact local result directory contains 698 files and 56,448,612 bytes. The
prepared public archive includes the canonical score table, manifest,
checkpoints, aggregate analysis, frozen guides, and all preserved successful and
failed trajectories. Only the ephemeral supervisor PID is omitted. The archive
is distributed separately so ordinary source clones remain small; see
[RESULTS_DATA.md](RESULTS_DATA.md).

The preregistered design and grader definitions are documented in
[EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md). The failed v1 treatment is
summarized there and in the source-grounded-v2 protocol; its chronological
engineering reports remain recoverable from Git history.

## Acknowledgements and links

StudyLoop builds on StudyBench and the ideas introduced by *Machine Studying*.
The evaluated corpus is the [DSPy](https://github.com/stanfordnlp/dspy)
repository, and local answer inference was served by
[Ollama](https://github.com/ollama/ollama). Exact revisions, licenses, and raw
data attribution are recorded in [RESULTS_DATA.md](RESULTS_DATA.md).
