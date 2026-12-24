# Troubleshooting and error log

Every error hit while building this project, in the order it happened. Each entry records:
- **Symptom:** what was seen.
- **How it was found:** the command, test or check that exposed it.
- **Diagnosis:** the steps that narrowed it down.
- **Root cause.**
- **Fix.**
- **Verify:** how to confirm the fix.
- **Lesson:** what a developer should take away.

The list includes my own bugs caught in review, not just environment failures. Status is **fixed** unless marked **OPEN**.

A general debugging method this log keeps returning to:
1. **Reproduce on the smallest input.** Use `--limit`, `--sample` or a single query.
2. **Compare against an independent reference.** The batch pipeline is the reference for streaming, and the raw files are the reference for features.
3. **Read the bottom of the error, not the top.** Find the first frame in your own code.
4. **Check that a test can fail before trusting it passes.** Break the code on purpose and watch the test catch it.

---

## Phase 0: environment

### T1. `uv lock`: "there is no version of triton==3.9.0+...rocm10.2.0"

- **Symptom:** the first `uv lock` failed for the `sys_platform == 'win32'` part of the resolution, even though torch itself was found.
- **How found:** running `uv lock` after adding AMD's index to `pyproject.toml`.
- **Diagnosis:**
  - The error said torch requires a `triton` version that doesn't exist.
  - Listing AMD's index (`curl .../whl-next/triton/`) showed only `linux_x86_64` triton wheels.
  - Checking the working Windows install (`importlib.metadata.requires('torch')` in the moderation project's venv) showed the Windows torch wheel does **not** require triton.
- **Root cause:** uv resolves every platform at once and reads one wheel's metadata as if it applied to all of them. AMD's Linux wheel requires triton and its Windows wheel doesn't, so uv wrongly demanded triton on Windows.
- **Fix:** `override-dependencies = ["triton ; sys_platform == 'linux'"]` under `[tool.uv]`.
- **Verify:** `uv lock` resolves, and `import torch` works on Windows.
- **Lesson:** when a resolver says a package "does not exist", check which platforms the package is published for, and what the *installed* package actually requires. Lockfile tools assume consistent metadata across wheels, and vendor indexes don't always provide it.

### T2. `uv lock`: "there is no version of amd-torch-device-gfx12-0"

- **Symptom:** the next `uv lock` failed on a different AMD package.
- **How found:** re-running `uv lock` after T1.
- **Diagnosis:**
  - I added each missing package to `[tool.uv.sources]` one at a time, but the error didn't change.
  - Listing the packages in the working venv (`pip list | grep -iE "^(amd|rocm|torch)"`) gave the full set of 7 AMD packages.
  - uv's docs confirmed the cause: `[tool.uv.sources]` only applies to **direct** dependencies.
- **Root cause:** the AMD index is marked `explicit` (used only for named packages), so transitive packages can't be fetched from it.
- **Rejected alternative:** making the index non-explicit. Listing AMD's index showed it also hosts its own numpy, jinja2, pillow and others, which could have been silently swapped in.
- **Fix:** list all 7 AMD runtime packages as direct dependencies with a `sys_platform == 'win32'` marker.
- **Verify:** `uv lock` resolves 120 packages, and every AMD package in `uv.lock` comes from the AMD index.
- **Lesson:** keep vendor indexes explicit and name what comes from them. A convenient non-explicit index can quietly replace common packages.

### T3. `uv sync`: "The wheel is invalid: Invalid entry point name in [console_scripts]: amdclang++"

- **Symptom:** the lock worked, but `uv sync` refused to install `rocm-sdk-core`. Afterwards, `import torch` failed with `UnboundLocalError: cannot access local variable 'py_module'`.
- **How found:** running `scripts/check_gpu.py` right after the sync.
- **Diagnosis:**
  - The `import torch` traceback ended in `rocm_sdk.find_libraries`, so a ROCm runtime package was missing.
  - The sync log named `rocm_sdk_core` and the invalid entry point.
  - The moderation project had installed the same wheel with pip without trouble.
- **Root cause:** the wheel declares a command named `amdclang++`. `+` isn't allowed in entry-point names under the packaging spec. uv enforces the spec strictly, and pip doesn't.
- **Fix:**
  - `uv sync --frozen --inexact --no-install-package rocm-sdk-core`, then `pip install --no-deps --index-url https://stable.repo.amd.com/rocm/whl-next/ rocm-sdk-core==10.2.0` (the same version as the lock).
  - `--inexact` was added later (see T3b).
  - `scripts/setup-venv.sh` does both.
- **Verify:** `bash scripts/setup-venv.sh` ends with `GPU: AMD Radeon RX 9070 XT` and a training step.
- **Lesson:** when a strict tool rejects a vendor artifact, install that one artifact with the lenient tool, pinned to the locked version, and script it so nobody has to remember.

### T3b. A later `uv sync` silently removed the pip-installed package

- **Symptom:** after adding a dependency and re-syncing, `import torch` broke again with the same `UnboundLocalError`.
- **How found:** the sync output listed `- rocm-sdk-core==10.2.0` (a removal), and the GPU check failed.
- **Root cause:** `uv sync` is exact by default. It removes anything not in the lock, and rocm-sdk-core was deliberately left out of uv's install.
- **Fix:** add `--inexact` to every sync. It's in `setup-venv.sh` and in the GUIDE's re-sync command.
- **Verify:** re-run the sync, then `python scripts/check_gpu.py`.
- **Lesson:** read the `-` lines in a package manager's output, not just the `+` lines.

### T4. Spark image was 6 GB

- **Symptom:** `docker image ls` showed 6.01 GB for an image that should hold a JRE plus PySpark.
- **How found:** checking the image size after the first build, as a habit.
- **Diagnosis:**
  - `docker history recsys-spark:dev` showed a 3.04 GB layer from `uv sync`.
  - `du -sh /opt/venv` inside the image showed only 754 MB, so the rest wasn't the venv.
- **Root cause:** uv's download cache (`/root/.cache/uv`) stayed in the layer.
- **Fix:** `UV_NO_CACHE=1` in the Dockerfile.
- **Verify:** the image is 1.86 GB.
- **Lesson:** `docker history` shows which instruction made an image big. Package caches are the usual culprit.

### T5. PySpark warning: "does not yet fully support pandas >= 3.0.0"

- **How found:** the Spark smoke test's output.
- **Fix:** pin pandas 2.3.3 (the newest 2.x) everywhere (DECISIONS D0.4).
- **Lesson:** don't ignore compatibility warnings at setup time. They become confusing bugs later, far from their cause.

### T6. First commit captured stale file versions

- **Symptom:** the first commit didn't include `src/data/__init__.py` or the `.gitignore` fix.
- **How found:** `git status` after committing still showed modified files.
- **Diagnosis:** the command chain was `git rm -r --cached . && git add -A && git commit`. `git rm` refused to run ("staged content different from both the file and the HEAD"), but the commit ran anyway because it came after a `;` rather than a `&&`.
- **Fix:** a follow-up commit with the correct content (b224167). History wasn't rewritten.
- **Lesson:** chain dependent git steps with `&&`, and run `git status` after every commit.

### T7. `src/data/` was missing from git

- **Symptom:** the package folder `src/data/` was never staged.
- **How found:** reviewing the staged file list before committing. Every `src/*` package appeared except `data`.
- **Root cause:** the `.gitignore` rule `data/` matches a folder named `data` at **any** depth.
- **Fix:** anchor it to the repo root with `/data/`.
- **Verify:** `git ls-files src/data` lists the files, and `git check-ignore -v data/x.parquet` still matches.
- **Lesson:** gitignore patterns without a leading `/` match anywhere. Check that ignore rules don't catch source folders that share a name.

---

## Phase 1: data pipeline

### T8. Download fails: "schannel: SEC_E_UNTRUSTED_ROOT" from files.grouplens.org

- **Symptom:** `curl` from Git Bash refused the HTTPS connection.
- **How found:** the first download attempt.
- **Diagnosis:**
  - `openssl s_client -connect files.grouplens.org:443` showed a complete, valid chain (`Verify return code: 0`) ending at emSign Root CA - G1.
  - Python with `certifi` (Mozilla's CA bundle) connected fine.
  - So the server was fine. The Windows certificate store, which Git Bash's curl uses through schannel, lacks that root.
- **Rejected:** `curl -k`, which turns off verification. That's never acceptable for a data download.
- **Fix:** `scripts/download_data.py` downloads with `certifi` and full verification, then checks GroupLens' published MD5.
- **Verify:** `md5 6b51fb2759a8657d3bfcbfc42b592ada OK`.
- **Lesson:** a TLS error means either the server is broken or your trust store differs from others'. Check the chain with `openssl s_client` before changing anything, and fix trust, never verification.

### T9. Leakage tests had to be shown to fail

- **Not an error, a check.** A leakage test that passes might pass because it tests nothing.
- **How done:** remove the tag time filter from `features_spark.py` on purpose and re-run the tests.
- **Result:** both tag tests failed (2 failed, 9 passed). They pass again once the filter is restored. A separate test also checks that late tags actually exist in the raw data, so the tag test can't pass on an empty case.
- **Lesson:** do this "mutation check" for every safety test. Break the thing it guards, and watch it fail.

---

## Streaming (Phase 1 extension)

### T10. Synthetic event generator used a made-up rating distribution

- **Symptom:** none at run time. It was a correctness bug in my own code.
- **How found:** reviewing the code right after writing it. The docstring said "ratings by the train rating distribution", but the code had a hard-coded array of guessed percentages.
- **Fix:** compute the distribution from the real train split (`value_counts(normalize=True)` on `split=train`).
- **Lesson:** if a comment claims data comes from somewhere, check the code reads it from there. Hard-coded "realistic" constants drift from reality silently.

### T11. Idle-stop logic in the streaming job could never trigger reliably

- **Symptom:** none yet. It was caught in review before it ran.
- **How found:** reading the loop. It summed `numInputRows` over `query.recentProgress`, which Spark caps at the last ~100 progress reports. As old reports drop off, the sum keeps changing even with no new data, so "idle" would keep resetting.
- **Fix:** watch only `lastProgress`. Each time a new batch id appears, reset the idle timer if that batch had rows. Stop after N seconds with no rows.
- **Lesson:** know whether an API returns a full history or a bounded window before building logic on top of it.

### T12. `ModuleNotFoundError: No module named 'src'` when running a script

- **Symptom:** `python scripts/stream_parity.py` failed on `from src.config import ...`.
- **How found:** the first run.
- **Root cause:** running a file puts *its folder* (`scripts/`) on `sys.path`, not the repo root.
- **Fix:** move code that imports `src` into the package (`src/streaming/parity.py`) and run it as `python -m src.streaming.parity` from the repo root.
- **Lesson:** a script under `scripts/` should be standalone. Anything that imports project code runs as a module with `-m`.

### T13. Redis user history disagreed with the batch features for 12 of 3,494 users

- **Symptom:** the parity check passed on raw events but reported `history_mismatches: 12`.
- **How found:** `python -m src.streaming.parity`, which compares every user's Redis history with the newest 50 positives computed by pandas from the batch data.
- **Diagnosis:**
  - For each mismatching user, I printed the number of positives, how many tied at the 50th item's timestamp, and the items only one side had.
  - Every mismatching user had more than 50 positives **and** several ratings in the same second at the cutoff (one had 83). The differences were exactly the tied items.
  - These users rated many movies at once (bulk imports).
- **Root cause:** a different tie-break.
  - The batch features order by (time desc, movieId desc), numerically.
  - Redis sorted sets break equal scores by the member's **text**, and "94070" sorts after "152081" as text. So `ZREMRANGEBYRANK` dropped different tied items.
- **Fix:** put the tie-break in the score: `ts * 1,000,000 + movieId`. That's at most about 1.6e15, below 2^53, so it's exact as a double. The order then matches the batch code. Readers recover the time as `score // 1,000,000`.
- **Verify:** parity reports 0 mismatches on the smoke set, and again on the full 4.97M-event replay across 30,915 users.
- **Lesson:** whenever two systems compute "the top N", check that they break ties the same way. Real data has far more exact ties than you'd expect.

### T14. Producer tried IPv6 first and logged connection failures

- **Symptom:** `Connect to ipv6#[::1]:9092 failed` lines, plus about 2 seconds of delay before producing.
- **How found:** the producer's console output.
- **Root cause:** `localhost` resolves to both `::1` and `127.0.0.1`, but Docker binds the port on `127.0.0.1` only. librdkafka tries IPv6 first. Kafka's advertised listener also said `localhost`, so the client went back to `localhost` after bootstrapping.
- **Fix:** use `127.0.0.1` as both the producer bootstrap address and Kafka's `EXTERNAL` advertised listener.
- **Lesson:** with Kafka, the address the client ends up using is the advertised listener, not the one you passed in. Make both concrete.

### T15. Raw Parquet sink appeared to contain 199,768 duplicate events after the crash test

- **Symptom:** after the crash-and-restart replay, parity found 5,171,554 streamed rows against 4,971,786 replayed, with 199,768 duplicates. The Redis history was still perfect.
- **How found:** `python -m src.streaming.parity` after the crash test, which kills the job partway through, then restarts it from its checkpoint.
- **Diagnosis:**
  - 199,768 is about one micro-batch (`maxOffsetsPerTrigger` is 200,000). The job was killed while writing that batch, and the restart wrote it again, as it should.
  - Spark's file sink is exactly-once *for readers that use its `_spark_metadata` commit log*: files from an uncommitted batch stay on disk but aren't listed in the log.
  - My parity check read the folder directly with pyarrow, which doesn't know about the log.
- **Root cause:** a bug in the check, not in Spark.
- **Fix:** `committed_files()` in `src/streaming/parity.py` reads the log (the latest `N.compact` file plus later numbered logs) and loads only those files. Writing it hit two small bugs of its own:
  - **Hidden `.crc` files:** Hadoop also writes hidden checksum files (`.9.compact.crc`) into the log folder, and `int(name)` crashed on them. Fix: only read names matching `\d+(\.compact)?`.
  - **Paths with three slashes:** log paths look like `file:///work/data/...`. Stripping `file:` left `//data/...`, which Windows read as a network path (`WinError 53`). Fix: `urlparse(path).path`.
- **Verify:** parity on the crash test reports 4,971,786 rows, 0 duplicates, and 662 uncommitted files ignored. The unit test `test_committed_files_skips_uncommitted_batches` covers the orphan file, the compact file and `.crc` files.
- **Lesson:** "exactly once" is a contract between a writer *and* its readers. Any tool that reads a streaming sink's output must honor the sink's commit protocol, or it sees partial and duplicate data.

### T16. Trending query died with `java.lang.StackOverflowError` after a restart (OPEN, intermittent)

- **Symptom:** in the first crash-and-restart run, the trending query's thread died with `StackOverflowError`. It stopped at window end 2019-03-19, while the data runs to 2019-11-21.
- **How found:** `docker logs stream-job2`. Also, the final batch ids differed between queries (raw 25, history 26, trending 20).
- **Diagnosis:**
  - Matching the query id in the error to `data/stream/_chk/*/metadata` identified it as the trending query.
  - The stack trace holds only `java.util.regex.Pattern` frames, cut off at the JVM's default 1,024 frames, so the calling code is hidden. The JVM recursed in a regex on a very long string.
  - Redis showed 0 failed commands (`INFO commandstats`). The 371 `ERR` entries in `INFO errorstats` match the 371 client `HELLO` handshakes, which are harmless. So Redis isn't the cause.
  - **Isolation runs, none of which reproduced it:**
    - trending alone on a fresh checkpoint
    - trending alone, killed and restarted
    - all three queries, killed and restarted
    - the exact original conditions: producer running at the same time, kill, restart
    - the 4.97M throughput run and both latency runs
  - The only difference from the failing run: that run's restarted job used code from before the error-logging wrapper was added.
- **Status:** not reproduced in 5 further runs. Ready to diagnose if it recurs:
  - **Error log:** any Python error from a micro-batch function goes to `data/stream/metrics/errors.log` first (`logged()` wrapper).
  - **Full stack traces:** the driver JVM now prints up to 20,000 frames (`-XX:MaxJavaStackTraceDepth=20000` in `src/data/spark.py`), so the code calling the regex will appear.
  - **Detection:** the job now notices a dead query thread (T18).
- **Next step if it recurs:** read the first non-regex frame in the full trace. If it is Spark's error-message redaction or Python exception conversion, the real error is in `errors.log`.

### T17. Latency benchmark at 10,000 events/s produced no data

- **Symptom:** `stream_benchmark.sh latency 10000` printed the producer's report, but no latency report, and the metrics file didn't exist.
- **How found:** the benchmark's missing output, then `ls data/stream/metrics/` (empty).
- **Root cause:** a race between the job's idle timer and the producer's start.
  - The job's idle-stop timer started when Spark started.
  - The script starts the producer 25 s after launching the container.
  - Spark started in about 10 s, so with `--idle-stop 15` the job stopped at about 25 s, just as events began.
  - The 2,000 events/s run only worked by luck of timing.
- **Fix:** the idle timer starts only after the first non-empty batch.
- **Verify:** the 10,000 events/s run completes: 1,163,640 events, latency p50 1.89 s.
- **Lesson:** any "stop when idle" rule needs a defined start condition. Otherwise it races with whatever is supposed to make it busy.

### T18. The job didn't notice its trending query had died (found while diagnosing T16)

- **Symptom:** in the T16 run, the job kept running and exited normally, as if everything had succeeded.
- **How found:** reasoning about why the monitor loop, which checks `query.exception()` every 5 s, never raised.
- **Root cause:** `StackOverflowError` is a Java `Error`, not an `Exception`. It killed the query's thread without setting `exception()`.
- **Fix:** the loop also checks `query.isActive` and raises `RuntimeError("... stopped without an exception")` if a query stopped by itself.
- **Lesson:** monitor whether a worker is alive, not only whether it reported an error. Some failures can't report themselves.

### T19. IPv6 warnings came back after the Kafka listener fix

- **Symptom:** the T14 fix (advertise `127.0.0.1`) seemed to work, then `Connect to ipv6#[::1]:9092 failed` reappeared.
- **How found:** producer output during the synthetic load test.
- **Root cause:** I edited `compose.yaml` but never recreated the Kafka container, so it was still running with the old environment.
- **Fix:** `docker compose --profile stream up -d kafka` recreates changed services.
- **Verify:** `docker inspect ... --format '{{range .Config.Env}}{{println .}}{{end}}' | grep ADVERTISED` shows `EXTERNAL://127.0.0.1:9092`, and producing 1,000 events logs 0 errors.
- **Lesson:** editing `compose.yaml` changes nothing until the service is recreated. Check the running container's config, not the file.

### T20. The raw sink writes many small files (noted, not yet fixed)

- **Observation:** after one full replay, `data/stream/events` holds 15,130 committed Parquet files. Each micro-batch writes one file per event date it touches, and a batch spans many dates when replaying years of history quickly.
- **Impact:** slow listing and reads later. It doesn't affect correctness.
- **Planned fix:** a periodic compaction job (rewrite each date partition into one file), or partition by event month for replays.

---

## Phase 2: baselines and two-tower

### T21. Evaluation targets included movies that did not exist yet

- **Symptom:** none at run time. It was a protocol flaw I caught while reviewing my evaluation-set builder.
- **How found:** reasoning about a user whose window spans 18 months. Their later ratings include films released after their prediction time τ.
- **Root cause:** targets were "every positive after τ", including movies nobody had rated by τ. No model can recommend a movie that doesn't exist yet, so these targets lower every model's recall by an unavoidable amount, and they dilute differences between models.
- **Fix:** drop targets whose first rating (by anyone) is after τ, and report the count. On validation: 10,781 of 610,774 targets dropped (1.8%), and 31 users left with no target.
- **Verify:** `test_targets_exist_at_tau` in `tests/test_eval_protocol.py`.
- **Lesson:** for every evaluation target, ask whether a perfect model could have predicted it with the information available at prediction time. If not, it's noise in the metric.

### T22. `TypeError: 'method' object is not iterable` in the evaluation-set tests

- **Symptom:** two tests failed on `zip(ev.targets, ev.mask, ...)`.
- **How found:** the first run of `tests/test_eval_protocol.py`.
- **Root cause:** `DataFrame.mask` is a built-in pandas method. `ev.mask` returned that method, not my column called `mask`. Attribute access only reaches a column when no method has the same name.
- **Fix:** rename the column to `seen`.
- **Lesson:** don't name DataFrame columns after DataFrame methods (`mask`, `count`, `index`, `values`, `rank`, `shape`), or always use `df["col"]`.

### T23. Every baseline scored Recall@10 = 0.0

- **Symptom:** popularity and recent popularity both reported recall 0.0 and coverage near 0.
- **How found:** the first popularity run. A popularity baseline scoring 0 on MovieLens is impossible, so it had to be a bug.
- **Diagnosis:** the popularity scorer returned `pop.expand(B, n)`, a *view* that shares memory with the single vector `pop`. The evaluator then masked each user's seen items in place with `scores[...] = -inf`. Every user's mask was written into the same storage, which is `pop` itself, so after a few batches almost every item was `-inf`. Recent popularity broke too, because it adds `1e-6 * pop` to break ties.
- **Fix:** the evaluator clones the scores before masking (`.clone()`).
- **Verify:** popularity reports 0.097 and recent popularity 0.137. The regression test `test_masking_does_not_modify_the_models_scores` checks that `pop` is unchanged after evaluation.
- **Lesson:** in PyTorch and NumPy, `expand`, slicing and `view` return views. Writing to a tensor you didn't create is risky: copy first, or write a test that checks the input is unchanged.

### T24. NDCG crashed when fewer than 10 items were ranked

- **Symptom:** `ValueError: operands could not be broadcast together with shapes (2,) (10,)`.
- **How found:** a unit test that ranks only 2 items.
- **Root cause:** the discount vector had length 10, but the hit vector was shorter.
- **Fix:** slice the discounts to the hit vector's length.
- **Lesson:** test metric code on edge cases (short lists, a single target, no hits), not just the typical case.

### T25. Investigated: was the two-tower model's high coverage caused by cold items tying?

- **Symptom:** after one epoch, the two-tower model had Coverage@10 of 0.19 (about 11,000 distinct movies across users' top 10s) but low recall.
- **Hypothesis:** every movie with no training positives gets the same zeroed embedding at evaluation. If that shared vector scores well for a user, thousands of identical cold movies tie and flood their top 10.
- **How tested:** loaded the checkpoint, ranked 2,000 users, and measured the share of top-10 slots held by zero-train movies.
- **Result:** 0.0%. The hypothesis was rejected.
- **Real cause:** in-batch softmax without logQ correction. Popular movies appear as negatives far more often, so the model learns to push them down. Recall falls and coverage rises. The no-correction model got *worse* every epoch on the monitor subset (0.107, 0.086, 0.079, 0.075), while both logQ variants reached about 0.175.
- **Lesson:** test a plausible hypothesis directly before "fixing" it. Here a 20-line check prevented an unnecessary change.

### T26. Leftover dead code in the training loop

- **Symptom:** none. It was found in review: `evaluate(...) if False else evaluate(...)`, a leftover from editing.
- **Fix:** removed.
- **Lesson:** reread a new file once before running it. Dead branches hide intent and confuse readers.

### T27. Progress script read a metric key that doesn't exist (`KeyError: 'recall@10'`)

- **Symptom:** the ablation loop's progress line printed a `KeyError: 'recall@10'` traceback after the first run. The same error had come up minutes earlier in a one-off check of the ALS reports.
- **How found:** the background monitor reported the traceback. The training log for that run was clean and its report file existed, so training itself had worked.
- **Diagnosis:** printed the first 600 bytes of a report JSON. Metrics are nested by user slice (`all`, `warm`, `new`), so the path is `d["all"]["recall@10"]["mean"]`. The top level holds only `model`, `params`, `users` and `coverage@10`.
- **Root cause:** I wrote a quick one-liner from memory of the report format instead of checking it. I made the mistake twice because I didn't check the file after the first failure.
- **Fix:** the monitor reads `d["all"]["recall@10"]["mean"]`. The training runs were unaffected and kept going.
- **Lesson:** when a helper script breaks, check whether the real job is affected before stopping anything. After a `KeyError` on a file you wrote yourself, print the file once rather than guessing again.

### T28. ALS fold-in scored exactly 0.0000 on long-tail recall (suspected bug, verified as a real effect)

- **Symptom:** in the validation ablation table, ALS fold-in had Tail Recall@10 = 0.0000, while the two-tower model had 0.0008, recent popularity 0.042 and the genome two-tower 0.012.
- **How found:** reading the table. A metric that's exactly zero for a strong model looks like a bug (wrong index space, items with no factors, a mask error).
- **How checked:**
  1. Per-user results: 9,993 users have tail targets. ALS fold-in hits none of them, while the two-tower model hits 43 and recent popularity 1,290. The metric itself works.
  2. Factors exist: 17,935 tail movies have ALS factors, so the zero isn't caused by missing rows.
  3. Factor norms: tail movies average 0.057 and head movies 0.677. Implicit ALS regularization shrinks movies with few positives toward zero.
  4. Re-ranked 2,000 users without masking: 0.00% of top-10 slots are tail movies.
- **Conclusion:** not a bug. ALS fold-in can't put a tail movie in the top 10 because tail factors are too small to compete. Overall recall rewards popular movies, which hides this.
- **Lesson:** check suspicious numbers from the bottom up (metric, inputs, model internals) before deciding whether they're bugs. Sometimes the finding is the result: here it's the clearest argument for reporting tail metrics alongside overall recall.

### T29. Test-split user cohorts were relative to t1, not to the test models' training data

- **Symptom:** in the test table, plain ALS (trained factors, which can only score users seen in training) reported a Recall@10 for the **new** user slice (0.1075). A "new" user should have no trained factor.
- **How found:** reading the test ablation table row by row. A value that should be impossible (n/a) wasn't n/a.
- **Diagnosis:** traced `user_cohort` back. `src/models/data.py` copied it from the Phase 1 split (`src/data/splits.py`), which defines cohorts from the train window before t1. For validation that's correct. For test, the models are refit on everything before t2, so users who first rated in the validation window are known to the test models but were still labelled "new".
- **Root cause:** a label defined once, for the raw data split, was reused for an evaluation whose training data is different. Nothing checked the label against the data the model actually trained on.
- **Fix:**
  - `data.py` now computes the cohort from the split's own pre-cutoff data. Warm means at least 5 positives, light means some ratings, new means none.
  - Both evaluation sets were rebuilt. Validation is identical (0 users changed). On test, history, targets and τ are identical and only labels changed: 2,198 users, 2,148 of them "new" to "warm".
  - `src/models/relabel.py` re-attached the corrected cohorts to the saved per-user results and recomputed slice summaries. No model was retrained, because cohorts don't affect rankings.
- **Verify:** new test `test_user_cohort_matches_split_training_data` checks that every "new" user has zero positives in that split's `train.npz` and every "warm" user at least 5. It failed on the old test set and passes now. Plain ALS's new slice is now n/a.
- **Impact:** overall test metrics are unchanged. The warm/new slices changed; for example, ALS fold-in on new users went from 0.222 to 0.244. The Phase 1 figure "new users hold 90% of test positives" is correct for the raw split, but evaluated test users are 67% new (DATA.md note).
- **Lesson:** a cohort, like any feature, has a time reference. Tie it to the cutoff of the model being evaluated, and test it against the data that model actually trained on.

### T30. Mojibake in MovieLens tags ("AlmodÃ³var"), and why lowercasing hid most of it

- **Symptom:** while preparing Phase 3 embedding text, a movie's top tags printed as `comedinha de velhinhos engra�ada`, twice, as two different tags.
- **How found:** spot-checking the text that would be sent to the embedding model.
- **Diagnosis:**
  1. The `�` was the Windows console failing to render the character. The bytes needed checking directly.
  2. Raw `tags.csv` is valid UTF-8 (0 invalid lines, 0 replacement characters), so our ingest read it correctly.
  3. The bytes for "engraçada" were `engra\xc3\x83\xc2\xa7ada` (double-encoded) and `engra\xc3\x83\xc6\x92\xc3\x82\xc2\xa7ada` (triple-encoded). Upstream, the text had been UTF-8, misread as Windows-1252, and saved as UTF-8 again.
- **Two traps found while fixing:**
  - Reversing with Latin-1 repaired only some tags: characters like `ƒ` exist in Windows-1252 but not Latin-1, so the round trip must use `cp1252`.
  - Repairing `tag_norm` fixed only 4 tags, because lowercasing had already turned `Ã§` into `ã§`, which no longer reverses. Repairing the raw `tag` before lowercasing fixed 286 distinct tags (544 tag applications).
- **Root cause:** mojibake in the source data, made worse by lowercasing in our pipeline.
- **Fix:**
  - `src/data/text_fix.py::repair_mojibake` reverses the Windows-1252/UTF-8 round trip, at most 3 times. It applies only when the round trip is lossless, so correct text is never changed.
  - `ingest_spark.py` applies it to the raw tag before computing `tag_norm`. `--only tags` rewrites just that table.
  - Features were rebuilt at both cutoffs. Movie titles were checked too: 0 needed repair.
- **Verify:** `tests/test_text_fix.py` checks double- and triple-encoded examples and that correct text (accents, CJK, empty, None) is unchanged. Movie 3's top tags now show the single repaired tag.
- **Impact:** only `top_tags` changed. No Phase 2 model used tags, so Phase 2 results are unaffected.
- **Lesson:** check the raw bytes before blaming a decoder, and repair text before normalizing it: lowercasing and trimming can destroy the evidence a repair needs.

### T31. Ollama `/api/embed` returns 400 "connection refused" to its own runner on large batches

- **Symptom:** `KeyError: 'embeddings'` in a quick script. The response was HTTP 400 with `{"error":"Post \"http://127.0.0.1:57498/tokenize\": dial tcp 127.0.0.1:57498: connectex: No connection could be made because the target machine actively refused it."}`. Later, the full embedding run died with the same error after 6 retries with backoff, on every variant.
- **How found:** printed the status and body instead of indexing the JSON blindly. When the retries ran out, I read the Ollama server log.
- **Diagnosis:**
  1. **Not a crash.** The log shows the runner (`llama-server.exe`) started once and was still `listening on http://localhost:57498`, with no errors. `ollama ps` showed the model loaded.
  2. **First hypothesis (wrong):** a localhost versus 127.0.0.1 mismatch. That would fail every request, but single-text requests always worked.
  3. **Pattern:** the log showed the runner processing inputs one at a time, and Ollama tokenizes each input with its own HTTP call to the runner. A 256-text batch therefore opens about 256 connections at once.
  4. **Hypothesis:** on Windows, connections beyond a listener's accept backlog are reset ("actively refused") rather than queued.
  5. **Test:** 20 to 40 requests per batch size on real item texts:

     | Batch size | Requests failed | Throughput |
     |---|---|---|
     | 256 | 11 of 20 | 76 texts/s (failures waste time) |
     | 64 | 0 of 40 | 153 texts/s |
     | 32 | 0 of 40 | 150 texts/s |
     | 16 | 0 of 40 | 144 texts/s |

- **Root cause:** request fan-out inside Ollama overflowing the runner's connection backlog. Large batches bring no speed gain anyway, because the runner embeds texts one at a time.
- **Fix:** `src/llm/embeddings.py` sends batches of 32 (failure-free in the test, with margin below 64). `post_embed` keeps the retry with exponential backoff as a backstop. Retrying is safe because embeddings are deterministic: identical text gives bit-identical vectors alone or in any batch (max abs difference 0.0). Ollama's own configuration wasn't changed.
- **Verify:** the full run completes with no `embed failed` errors, and the four `llm_*.npy` files exist with shape [62423, 1024].
- **Lesson:** retries only help with random failures. A failure that depends on load needs smaller load. Measure the failure rate against the variable you suspect before choosing a fix, and don't record a root cause until a test supports it.

### T32. Background job "failed" before it started: a lint error in the chain

- **Symptom:** the background embedding job reported exit code 1 within seconds, with an empty log.
- **How found:** the log file didn't exist, so the embedding command never ran. Re-running the first command in the chain (`ruff check`) showed `E501 Line too long` in the file I had just edited.
- **Root cause:** I chained `ruff check && (embedding loop) > log`, so a lint failure stopped the job, and its output went to the task file rather than the log I read first.
- **Fix:** formatted the file, then started the job again.
- **Lesson:** when a background job fails instantly, look at the first command in the chain before suspecting the long-running part.

### T33. H1a script: Spearman crashed on an object-dtype column, and the "resumable" cache saved only at the end

- **Symptom:** after about 25 minutes of prompting, `scipy.stats.spearmanr` raised `AttributeError: 'float' object has no attribute 'shape'`. The background task still reported exit code 0, because the command was piped into `tail`.
- **How found:** the expected report `reports/phase3/val/h1a.json` was missing, so I read the task output instead of trusting the exit code.
- **Root causes:**
  1. Scores were read from the cache with object dtype (Python integers, plus `None` for an invalid output). NumPy's averaging inside `spearmanr` fails on object arrays.
  2. The prompt cache was written once, after all prompts. A crash during prompting would have lost everything, despite the docstring promising resumability.
  3. The progress line labelled 724 duplicate masked prompts (movies sharing year and genres) as "cached", which was misleading.
- **Fix:**
  - Scores are converted with `pd.to_numeric(..., errors="coerce").astype(float)`, so `None` becomes NaN and invalid outputs are counted and excluded.
  - The cache is saved after every 200 answers.
  - The progress line reports `unique` prompts.
  - The re-run used the cached answers (0 new requests) and produced the report.
- **Lesson:**
  - A pipe into `tail` hides the real exit code, so check for the expected output file.
  - Convert model outputs to a numeric dtype at the boundary.
  - "Resumable" has to mean saving during the run, not only at the end.

### T34. llama-server silently ran on the CPU (17 tokens/s): the ROCm build couldn't load its GPU backend

- **Symptom:** a reranker request took 46 s. H1a in Phase 3 had also been slower than expected (about 25 minutes for 2,202 prompts).
- **How found:**
  1. Timed four output formats to test the suspicion that the JSON-schema grammar was slow. Generation was 16.7 to 17.0 tokens/s **with or without** a schema, so the grammar wasn't the cause.
  2. 17 tokens/s is far below the serving project's measurement for the same model and GPU (65 tokens/s at BF16, single request).
  3. Windows GPU memory counters showed no process using more than 0.7 GB, while a 4B Q8 model on the GPU needs over 4 GB.
  4. `llama-server.exe --list-devices` printed `Available devices: (none)` for the ROCm build. The Vulkan build listed the RX 9070 XT.
- **Root cause:**
  - The official `win-rocm` llama.cpp zip bundles the HIP runtime but not `hipblas.dll` / `rocblas.dll`. llama.cpp's release workflow expects them from AMD's ROCm Python wheels on PATH; the serving project documented this in its GUIDE step 1.4.
  - Without them, `ggml-hip.dll` fails to load (Windows error 126) and llama.cpp **silently falls back to the CPU**.
  - My start script also passed `--log-disable`, which hid the startup messages.
- **Fix:** `scripts/llm_server.sh`:
  - puts `_rocm_sdk_libraries/bin` and `_rocm_sdk_core/bin` from **this repo's own .venv** first on PATH. They're the ROCm 10.2 wheels PyTorch already uses, and they work with the b13468 ROCm build.
  - **refuses to start** unless `--list-devices` shows `ROCm0`.
  - passes `--device ROCm0` and keeps the server log.
- **Verify:** `--list-devices` shows `ROCm0: AMD Radeon RX 9070 XT`. The server holds 6.6 GB of GPU memory, and the same reranker request takes 6.8 s at 107.5 tokens/s.
- **Impact on H1a:** its answers came from the CPU backend. The model and weights are the same, but numerics differ slightly between backends, so a few temperature-0 answers may differ on GPU. H1a is re-run on the GPU as a robustness check and both results are reported (DECISIONS D4.x).
- **Lesson:** a silent fallback is worse than a crash. Make the launcher assert the hardware you expect, never disable logs while bringing up a new setup, and compare new speeds against an earlier benchmark.

### T35. 23% of reranker outputs failed validation: one duplicated movie at the very end of the list

- **Symptom:** the 500-user reranker evaluation reported `fallback_duplicate_id` for 115 outputs (23%), even though a JSON schema constrains every `movie_id` to the 20 candidate IDs.
- **How found:** the evaluation's status counts. The H2 preregistration says a condition with more than 10% fallbacks can't be tested, so this had to be understood before H2 ran.
- **Diagnosis:**
  - Read all 115 failing outputs from the cache. 109 repeat exactly one movie (6 repeat two), and the first repeat is at output position 19 or 20 (quartiles 18 to 19).
  - The model loses track of which candidate it hasn't placed yet and repeats one at the end.
  - The schema can't prevent this: an `enum` constrains each value, but "each value at most once" across array items isn't something llama.cpp's grammar conversion enforces (JSON Schema `uniqueItems` compares whole objects, and these differ in `short_reason`).
- **Root cause:** a listwise output of 20 items with free-text reasons is long (about 700 tokens). A 4B model's bookkeeping slips at the tail.
- **Fix:**
  - Tail repair (PREREGISTRATION Amendment 3, written before any H2 output): when the first 10 entries are distinct valid IDs, later repeats are dropped and missing candidates appended in displayed order. Status `ok_tail_repaired`.
  - A repeat in the top 10, an unknown ID, or unparseable output still falls back.
  - The plan's strict rule is still computed and reported next to it.
- **Verify:**
  - `tests/test_reranker_parse.py` covers the strict and repaired rules.
  - On the 500 users, fallbacks drop from 23% to 0.2% (1 output with a repeat in the top 10).
  - The reranker's NDCG@10 difference from the retriever is −0.002 (strict) and −0.004 (repaired), with CIs containing 0 either way, so the repair doesn't change the conclusion.
- **Lesson:** look at where the failures are before tightening or loosening a validator. Here every failure sat below the part of the list that's measured, which justified a narrow repair instead of discarding whole rankings.

### T36. The same prompt at temperature 0 gives a different answer on the CPU and the GPU (4.5% of H1a scores)

- **Symptom:** the H1a re-run on the GPU (D4.2) disagreed with the CPU run on 130 of 2,926 scores, although the model file, prompts, seed and temperature (0) were identical.
- **How found:** joining the two score files on movieId and comparing each score column.
- **Root cause:** not a bug. Temperature 0 makes decoding greedy, but the logits themselves come from floating-point matrix products, and the CPU and ROCm backends add them in different orders and precisions. When two tokens are nearly tied, a tiny difference picks the other one, and the rest of the answer follows from it. Batching several requests at once (`--parallel 4`) can have the same effect within one backend.
- **Fix:** none needed. Record the backend with every LLM result (the GPU fix in T34 made this a reported field), keep the caches per backend, and treat a different backend as a robustness check, not a reproduction.
- **Verify:** `reports/phase3/val/h1a.json` and `h1a_gpu.json` give the same conclusion: named-minus-masked +0.340 vs +0.343.
- **Lesson:** "temperature 0" means repeatable on the same hardware and settings, not identical everywhere. Compare conclusions across backends, not raw outputs.

### T37. The position-bias curve could have been an artifact of my own tail repair

- **Symptom:** the audit chart showed later input positions ranked steadily lower. A reviewer could fairly ask whether the parser caused it.
- **How found:** re-reading the Amendment 3 repair while writing up the audit: missing candidates are appended in the order they were shown, so an item the model dropped from a late position lands at the end, which pushes late positions down without any model bias.
- **Fix:** `reranker_bias.py` now repeats the position statistics on outputs that needed no repair (`unrepaired_only` in the JSON, and a section in `reports/reranker_audit.md`).
- **Verify:** on the 113 unrepaired outputs the effect holds: position 1 ranked first 18.6% (p = 1.9e-7), Spearman 0.79 between input position and mean output rank.
- **Lesson:** after adding any repair or fallback, check every downstream statistic it could bias, and report the result without it.

### T38. The API container could not start: `Bind for 127.0.0.1:8000 failed: port is already allocated`

- **Symptom:** `docker compose --profile serve up -d redis api` started Redis but not the API.
- **How found:** the compose error message.
- **Root cause:** another project on this machine (llm-serving-bench) runs a kind cluster whose gateway is mapped to 127.0.0.1:8000.
- **Fix:** the API is published on 127.0.0.1:8010 (`compose.yaml`; inside the container it still listens on 8000).
- **Lesson:** check which host ports are in use (`docker ps --format '{{.Ports}}'`) before picking one for a new service.

### T39. Throughput fell as concurrency rose: 127 requests/s with 1 user, 88 with 32

- **Symptom:** the first load test (one uvicorn worker) gave p95 17 ms at 1 user, 216 ms at 8 and 690 ms at 32, with lower throughput at every step up.
- **How found:** `src/serving/loadtest.py`; more users should never mean fewer requests per second on a CPU-bound service with idle cores.
- **Root cause:** numpy's OpenBLAS (`numpy.show_config()` in the image: scipy-openblas, MAX_THREADS=64) starts one thread per core for each fold-in solve, and FastAPI runs synchronous endpoints in a thread pool. Many concurrent requests times one BLAS thread per core oversubscribe the CPU, and one Python process serializes the rest.
- **Fix:** `OPENBLAS_NUM_THREADS=1` and `--workers 4` in `compose.yaml` (`API_WORKERS` to change it). 8 users: 635 requests/s at p95 26.6 ms. 8 workers gave the same numbers and filled the 1 GB memory limit, so 4 stays.
- **Lesson:** in a service that handles many small requests in parallel, give each request one BLAS thread and scale with processes.

### T40. `NameError: name 'np' is not defined` after moving the reranker protocol into its own module (my mistake)

- **Symptom:** importing `src.rerank.h2_deference` failed right after the protocol functions moved to `src/rerank/protocol.py`.
- **How found:** ruff (F821) and an import check of every Phase 4 script, run straight after the move.
- **Root cause:** `make_prompt` kept the type hint `history: np.ndarray`, but the new module deliberately does not import numpy.
- **Fix:** dropped the hint (the function only indexes the history). Phase 4 tests pass and all Phase 4 scripts import.
- **Lesson:** after moving code between modules, run the linter and import every caller before anything else.

### T41. The committed dataset statistics were from the synthetic test data (my mistake)

- **Symptom:** `reports/data_stats.json` listed 2,973 test ratings. The real test split has 2,511,395.
- **How found:** comparing the file with `docs/DATA.md` while writing a report from the committed results (2026-12-24).
- **Root cause:** the test fixture runs `src.data.stats` on synthetic data. `stats.py` wrote the committed copy for every run without `--sample`, so running the tests replaced the real file, and Phase 1 was committed in that state.
- **Impact:** only this file. DATA.md had the real numbers, and no code reads the JSON.
- **Fix:** only a run on `configs/data.yaml` writes the committed copy. The real file was restored from `data/full/reports/`.
- **Verify:** `tests/test_stats_report.py` runs the synthetic pipeline and checks that the committed file still counts 25,000,095 ratings. It fails with the old condition.
- **Lesson:** tests must not write to committed files. Check a results file against the write-up before committing it.
