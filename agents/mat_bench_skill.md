Run the mat-agent-bench benchmark against a benchmark server.

## Overview

You will authenticate with an API token, create a session and an evaluation run, fetch activated tasks, execute each task in an isolated workspace, submit your deliverables, and poll the asynchronous grading job for results.

## Configuration

- Server API base URL: `{SERVER_URL}`
- API Token: `{TOKEN}`

```bash
export SERVER_URL="{SERVER_URL}"
export TOKEN="{TOKEN}"
```

## Workflow

**Step 1 — Create a session**

```bash
SESSION=$(curl -fsS -X POST "$SERVER_URL/sessions" \
  -H "X-API-Token: $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"model_name": "<model>"}' | jq -er '.session_id')
```

**Step 2 — Create an evaluation run and list activated tasks**

Create a run (pass `{}` for all hosted questions, or filter with `capability`, `task_type`, `domain`, `difficulty`, `question_ids`, `limit`):

```bash
RUN_ID=$(curl -fsS -X POST "$SERVER_URL/runs?session_id=$SESSION" \
  -H "X-API-Token: $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{}' | jq -er '.run_id')

curl -fsS "$SERVER_URL/runs/$RUN_ID/tasks" \
  -H "X-API-Token: $TOKEN" | jq '.tasks[] | {question_id, capability, domain, difficulty}'
```

**Step 3 — For each activated question `{id}`**

a. Fetch full task details (this starts the run-scoped timer for `{id}` — REQUIRED before submitting):
```bash
curl -fsS "$SERVER_URL/runs/$RUN_ID/tasks/{id}" \
  -H "X-API-Token: $TOKEN"
```
Response includes `{run_id, question_id, prompt, data_files: [{key, path, filename}], ...}`.

b. Create a fresh local workspace directory for this question:
```bash
mkdir -p "/tmp/mat_bench/$RUN_ID/{id}"
cd "/tmp/mat_bench/$RUN_ID/{id}"
```

c. Download each data file listed in `data_files` (skip if `data_files` is empty):
```bash
curl -fsSL -o "{filename}" "$SERVER_URL/questions/{id}/data/{filename}"
```

d. **Execute the task** — read the `prompt` and complete the task inside the workspace directory. Create all output files in that directory.

e. Submit results (requires `X-API-Token` and a unique `Idempotency-Key`):
```bash
JOB_ID=$(curl -fsS -X POST "$SERVER_URL/submit/{id}?run_id=$RUN_ID" \
  -H "X-API-Token: $TOKEN" \
  -H "Idempotency-Key: $RUN_ID-{id}-1" \
  -F 'meta={"answer": "<your final answer>", "model_name": "<model>", "num_turns": <N>, "duration_ms": <ms>, "usage": {"prompt_tokens": <N>, "completion_tokens": <N>, "total_tokens": <N>}, "tool_calls": [<see below>]}' \
  -F 'file1=@/tmp/mat_bench/'"$RUN_ID"'/{id}/output_file.ext' \
  -F 'file2=@/tmp/mat_bench/'"$RUN_ID"'/{id}/another_file.ext' | jq -er '.job_id')
```

Upload **all files you created** in the workspace directory, one `-F` field per file. Keep original filenames — the grader matches by filename.

f. Poll grading status until `completed` or `failed`:
```bash
curl -fsS "$SERVER_URL/grading-jobs/$JOB_ID" \
  -H "X-API-Token: $TOKEN"
```

g. Fetch the graded result for `{id}`:
```bash
curl -fsS "$SERVER_URL/results/{id}?run_id=$RUN_ID" \
  -H "X-API-Token: $TOKEN" | jq '.[0] | {question_id, run_status, passed, passed_count, total_count, overall_weighted_score}'
```

**Step 4 — Check overall session summary**

```bash
curl -fsS "$SERVER_URL/results?session_id=$SESSION" \
  -H "X-API-Token: $TOKEN"
```

## Tool call self-reporting (for grounding axis scoring)

Include a `tool_calls` list in the `meta` JSON to enable grounding axis scoring:

```json
"tool_calls": [
  {
    "step": 1,
    "tool_name": "bash",
    "args": {"command": "python compute.py"},
    "observation_excerpt": "energy = -12.3 eV",
    "succeeded": true
  },
  {
    "step": 2,
    "tool_name": "python",
    "args": {"code": "import pymatgen..."},
    "observation_excerpt": "Structure(Fe2O3)",
    "succeeded": true
  }
]
```

Each entry: `step` (1-based), `tool_name`, `args` (dict), `observation_excerpt` (first ~500 chars of output), `succeeded` (bool).

## Notes

- All `/sessions`, `/runs`, `/submit`, `/grading-jobs`, and `/results` endpoints require `-H "X-API-Token: $TOKEN"`.
- Work through questions sequentially unless told otherwise.
- Create a fresh workspace directory per question to avoid cross-contamination.
- Upload every file you created — the server evaluates based on file content.
- Grading is asynchronous: `POST /submit/{id}` returns `{attempt_id, job_id, status: "grading"}`; poll `GET /grading-jobs/{job_id}` before reading `GET /results/{id}?run_id=$RUN_ID`.
- Once a question receives a completed score, do NOT resubmit it in the same run/session.

## Starting

Begin by creating a session (`POST {SERVER_URL}/sessions`) and an evaluation run (`POST {SERVER_URL}/runs?session_id=$SESSION`), then work through each activated task in order.
