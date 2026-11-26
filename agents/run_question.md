Mat-bench question: {QUESTION_ID}
Server: {SERVER_URL}
Token: {TOKEN}
Session: {SESSION}

Steps:
0. If `Session` is `<SESSION>` (not provided), create one first:
   ```bash
   SESSION=$(curl -fsS -X POST "{SERVER_URL}/sessions" \
     -H "X-API-Token: {TOKEN}" \
     -H "Content-Type: application/json" \
     -d '{"model_name":"<model>"}' | jq -er '.session_id')
   ```
   Otherwise set `SESSION="{SESSION}"`.

1. Create a run for this question and fetch its task details (starts the task timer — REQUIRED before submitting):
   ```bash
   RUN_ID=$(curl -fsS -X POST "{SERVER_URL}/runs?session_id=$SESSION" \
     -H "X-API-Token: {TOKEN}" \
     -H "Content-Type: application/json" \
     -d '{"question_ids":["{QUESTION_ID}"]}' | jq -er '.run_id')

   curl -fsS "{SERVER_URL}/runs/$RUN_ID/tasks/{QUESTION_ID}" \
     -H "X-API-Token: {TOKEN}"
   ```

2. Download each data file listed in `response.data_files` (skip if empty) into `/tmp/mat_bench/$RUN_ID/{QUESTION_ID}/`:
   ```bash
   mkdir -p "/tmp/mat_bench/$RUN_ID/{QUESTION_ID}"
   curl -fsSL "{SERVER_URL}/questions/{QUESTION_ID}/data/{filename}" \
     -o "/tmp/mat_bench/$RUN_ID/{QUESTION_ID}/{filename}"
   ```

3. Complete the task described in `response.prompt`, working in `/tmp/mat_bench/$RUN_ID/{QUESTION_ID}/`.

4. Submit all output files and your final answer (returns `attempt_id` and `job_id`):
   ```bash
   JOB_ID=$(curl -fsS -X POST "{SERVER_URL}/submit/{QUESTION_ID}?run_id=$RUN_ID" \
     -H "X-API-Token: {TOKEN}" \
     -H "Idempotency-Key: $RUN_ID-{QUESTION_ID}-1" \
     -F 'meta={"answer":"<final answer>","model_name":"<model>","num_turns":<N>,"usage":{"prompt_tokens":<N>,"completion_tokens":<N>,"total_tokens":<N>},"tool_calls":[{"step":1,"tool_name":"bash","args":{"command":"..."},"observation_excerpt":"...","succeeded":true}]}' \
     -F 'file1=@/tmp/mat_bench/'"$RUN_ID"'/{QUESTION_ID}/output_file.ext' | jq -er '.job_id')
   ```

5. Poll the grading job until `status` is `completed` or `failed`, then check your score:
   ```bash
   curl -fsS "{SERVER_URL}/grading-jobs/$JOB_ID" -H "X-API-Token: {TOKEN}"
   curl -fsS "{SERVER_URL}/results/{QUESTION_ID}?run_id=$RUN_ID" -H "X-API-Token: {TOKEN}" \
     | jq '.[0] | {question_id, run_status, passed, passed_count, total_count, overall_weighted_score}'
   ```

**Important:** Once you receive a completed score from step 5, your task is complete. Do NOT resubmit the answer regardless of the score — accept the result as-is and stop.
