# Local Gemma compute constraints

Status: measured on 2026-07-29; the primary experiment freezes a 32,768-token
Ollama context.

This document is intended to supply the reproducibility and limitations section
of the eventual blog post or paper. It distinguishes the model's architectural
maximum from the context that the available inference hardware can sustain.

## Local inference environment

The documented answerer environment is:

- model: `gemma4:12b-it-qat`;
- parameters: 11.9B;
- quantization: Q4_0 QAT;
- model digest:
  `38044be4f923e5a55264ed7df4eaac2676651a905f735197c504045140c02bd3`;
- server: Ollama 0.32.5 on Linux;
- GPU: NVIDIA Quadro M4000 with 8 GB VRAM;
- host memory: 64 GB;
- model placement at a 4K context: approximately 90% GPU and 10% CPU;
- observed generation rate at 4K in the infrastructure setup:
  approximately 7-8 tokens/second;
- concurrency: one loaded model and one inference request at a time.

The model version, digest, quantization, capabilities, and runtime allocation
were re-verified by the context diagnostic described below.

## Why advertised context is not allocated context

The model metadata advertises a much larger architectural context window. Using
that full window is not practical merely because the model format permits it.
The model weights already occupy most of the 8 GB GPU. A longer context requires
a larger key-value cache and can increase CPU offload, memory use, prompt
processing time, and failure risk.

Context for one Gemma request includes:

```text
system instructions
+ evaluation question
+ frozen guide, when present
+ tool schemas
+ all earlier assistant/tool messages
+ room for the next generated answer
```

The former 4,096-token allocation is too small for a Search-20 agent or a
guide-augmented evaluation. The measured and selected allocation is 32,768
tokens.

## Capacity diagnostic

The diagnostic uses synthetic repeated text. It does not load StudyBench,
evaluation questions, gold answers, rubrics, or evidence.

With the SSH tunnel active:

```bash
uv run python -m src.diagnostics.context_capacity
```

The default run tests 16,384 and 32,768 tokens sequentially and saves the raw
report under:

```text
results/diagnostics/context-capacity-<timestamp>.json
```

Test 65,536 only after inspecting the 32K result:

```bash
uv run python -m src.diagnostics.context_capacity \
  --contexts 65536
```

Each candidate records:

- requested context allocation;
- actual prompt tokens evaluated;
- prompt and generation durations;
- total wall time;
- finish reason;
- loaded-model runtime status, including allocated context and VRAM placement
  when Ollama reports them;
- exact model tag and digest.

## Pre-declared decision rule

1. Freeze 32,768 when it completes reliably and its throughput is practical for
   sequential experiment runs.
2. Fall back to 16,384 only if 32,768 is unstable or operationally prohibitive.
3. Test 65,536 only if 32,768 shows sufficient hardware headroom.
4. Freeze one explicit context allocation across every study method, thinking
   mode, and evaluation budget.
5. Do not use silent conversation truncation or different contexts for
   different conditions.

The raw local diagnostic is retained at:

```text
results/diagnostics/context-capacity-20260729T215312Z.json
```

| Candidate | Prompt tokens | Wall time | Runtime placement | Result |
| --- | ---: | ---: | --- | --- |
| 16,384 | 9,898 | 211.97 s | 6.55/7.84 GB in VRAM; 1.29 GB outside VRAM | Passed |
| 32,768 | 19,728 | 432.84 s | 6.09/8.21 GB in VRAM; 2.12 GB outside VRAM | Passed and selected |
| 65,536 | not run | not run | not run | Rejected as unnecessary on this host |

Both candidates returned the required `OK` response with `done_reason=stop`.
Prompt ingestion throughput was approximately 48.9 tokens/second at 16K and
46.9 tokens/second at 32K. The 32K allocation therefore preserved similar
throughput per prompt token while providing the capacity needed for bounded
Search-20 histories and frozen guides.

The 60%-full 32K stress prompt took about 7.2 minutes to ingest. This is a
material compute constraint, but not an allocation failure. Testing 64K was not
justified: 32K already moved about 2.12 GB of the runtime allocation outside
VRAM and met the pre-declared capacity requirement.

## Frozen context decision

The primary experiment uses:

```text
num_ctx: 32768
num_predict: 2048
per-request timeout: 900 seconds
maximum tool output: 4000 characters per call
parallel inference requests: 1
```

The 900-second timeout was frozen after the first corrected live engineering
run. Five retrieval turns completed, but a code-heavy final generation exceeded
the former 300-second client timeout even though the SSH tunnel remained
healthy. The failed trajectory is retained and excluded from benchmark scoring.

This configuration must remain fixed across Base, Cheatsheet, StudyLoop,
evaluation thinking off/on, and every evaluation tool budget.

## Context-safe repository tools

The original harness allowed one tool response to contain 30,000 characters,
which could consume most or all of a local context window. The fixed default is
now 4,000 characters per tool response.

The same cap applies to every experimental cell. The evaluation prompt tells
Gemma to make focused searches, request narrow line ranges, and call at most one
tool per response. Tool errors and truncation remain visible in the trajectory.

Repository actions use a schema-constrained JSON conversation protocol rather
than Ollama's parsed `tool_calls` field. This adds the fixed tool schemas and
small JSON envelopes to Gemma's prompt context. The overhead is applied
identically to every experimental cell and is included in recorded prompt-token
counts.

With a 32K allocation, the 4,000-character cap is intended to leave room for a
Search-20 conversation, the frozen guide, tool schemas, and final answer. The
harness records:

- cumulative prompt tokens processed, for compute accounting;
- maximum prompt tokens observed in a single call, for context pressure;
- cumulative generated tokens;
- tool-call and file-read counts.

## Grading is outside the local context constraint

GPT-5.6 Sol performs grading through the OpenAI API. Large StudyBench evidence
payloads therefore do not consume Gemma's local context or GPU memory. This is
an intentional role separation, not extra answering assistance: GPT-5.6 receives
the candidate only after Gemma has produced its final answer and cannot change
the answer.

OpenAI grader token usage and cost remain separate from Gemma answerer compute
in all tables.

An early one-question engineering run illustrated the practical consequence of
these constraints: its Search-5 thinking-off cell took 475.3 seconds and its
thinking-on cell took 1,056.1 seconds. The completed experiment later moved the
same frozen workload to a faster accelerator rather than changing the protocol;
final compute and runtime measurements are reported in
[FULL_EXPERIMENT_RESULTS.md](FULL_EXPERIMENT_RESULTS.md).

## Limitation statement

The selected context is a compute-constrained operating point for the available
single-GPU host, not a claim about Gemma's theoretical maximum. A larger context,
faster accelerator, different quantization, or greater parallelism could change
absolute performance and runtime. The comparison remains internally controlled
because the selected model, digest, context, tool caps, concurrency, and
generation settings are fixed across conditions.
