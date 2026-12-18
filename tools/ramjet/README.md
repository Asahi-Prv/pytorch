# ramjet

ramjet builds your worktree on [Modal](https://modal.com) and runs a command or tests there, on GPUs your machine does not have. It takes the worktree as it is, edits and untracked files included, so there is nothing to commit or push, and you need no local build.

## Setup

```
pip install modal
modal token new
```

## Run a command

```
python -m tools.ramjet --gpu H100 run pytest test/test_nn.py -k linear
```

Everything after `run` is the command. It runs in the directory you run ramjet from, and ramjet exits with the command's exit code. The command gets no terminal and no input, so use `bash -c '...'` for pipes and `&&`. The sandbox stays warm for up to 15 minutes, so your next run skips the start.

## Run tests

```
python -m tools.ramjet --gpu L4 test test/dynamo
python -m tools.ramjet --gpu L4 test test/test_nn.py::TestNN::test_linear test/test_nn.py::TestNN
python -m tools.ramjet --gpu L4 test test/test_nn.py -- -k linear
python -m tools.ramjet --gpu L4 test --list test/dynamo
```

`test` runs the tests under each path through `run_test.py`, as CI does. Ramjet chooses how many containers to use for each run. A path is a test file, a directory of them, or a node id such as `test/test_nn.py::TestNN` or `test/test_nn.py::TestNN::test_linear`. Fully qualified test ids skip collection and run directly. Class node ids collect only that class. Arguments after `--` go to pytest. `--list` prints the tests and shards with their estimated execution time, cost and maximum container count.

A run ends with a summary: what it cost, how its tests ended and where their logs are. The same result goes to stdout as JSON, and the exit code is 1 if a test failed or did not run.

On GPU runs, ramjet defaults `PYTORCH_TESTING_DEVICE_ONLY_FOR=cuda` for files and directories (skipping CPU-only device-type tests) and `PYTORCH_TEST_EXCLUDE_HW_CLASSIFICATION=GENERIC` for directories (skipping hardware-agnostic `GENERIC` classes), matching CUDA CI; named files keep their `GENERIC` classes and explicit `::` node ids get neither default. Because a GPU `./test` run matches CUDA CI, run without `--gpu` (or set either variable to `""`) when you also want CPU-only and `GENERIC` test coverage. Your `PYTORCH_*` and `TORCH*` variables go to the containers, so `PYTORCH_TEST_WITH_SLOW=1` also runs the slow tests. Tests marked `@periodic` run by default (pass `--no-periodic` to exclude them).

## Options

Options go before `run` or `test`. `python -m tools.ramjet --help` lists every choice.

- `--gpu`: the GPUs, as Modal names them, such as `L4`, `A100-80GB`, `H100`, or `B200:8` for eight. Without it there is no GPU.
- `--cpu`, `--memory`: physical cores, and memory in MiB.
- `test --max-containers N` overrides automatic sizing with a total limit across pools. Use 0 for the original unbounded plan.
- `--no-periodic` (after `test`): exclude `@periodic` and `@periodic(hours=24)` tests.
- `--build-cuda`, `--python-version`: the CUDA and Python versions.
- `--build-force`: build now, even if nothing the build reads has changed since the last build.
- `--log-level`: `debug` shows more.

Build variables in your environment, such as `DEBUG=1`, `BUILD_TEST=0`, `USE_*`, or `TORCH_CUDA_ARCH_LIST`, apply to the build as they do locally. By default, ramjet builds only for the `--gpu` architecture you asked for (or CPU-only without `--gpu`).

## Cost

Modal bills your workspace for what ramjet uses.

- A cold single-arch CUDA build with an empty cache takes ~20-25 minutes and costs ~$2-3 (a cold CPU-only build takes ~10 minutes and costs ~$1).
- Subsequent cold builds in the workspace (new worktrees, teammates, or after a build image expires in 30 days) reuse the shared ccache volume and upstream base images, taking 0-4 minutes and costing $0.00-$0.15.
- Later builds are incremental (~1 minute, a few cents), and changes that the build does not read, such as most Python files, need no build.
- After `run`, the sandbox keeps billing while it stays warm.

### How Ramjet chooses the container count

After collection, Ramjet estimates the unbounded plan using the selected tests, previous Modal runs, file startup times and isolation requirements. The number of processes that can share a container depends on its CPU, memory and GPU. The same tests can therefore use different container counts on different machines.

Ramjet tries packing the work onto fewer containers. It picks the cheapest plan that fits all shards in one wave and stays within 5% of the unbounded execution time estimate. If no such plan saves money, Ramjet keeps the unbounded plan. Fully qualified tests that skip collection keep their isolated shards.

The time budget applies to predicted shard execution. Collection, worker availability and runtime variation can change the total elapsed time. To compare plans, run the following commands with your own paths. Both collect tests on Modal, which can incur charges.

```
python -m tools.ramjet --gpu L4 test --list test/dynamo
python -m tools.ramjet --gpu L4 test --list --max-containers 0 test/dynamo
```

Look for `estimate.containers`, `estimate.seconds` and `estimate.cost_usd` in the JSON output. Listing shows the initial plan without running a sample. Use `--log-level debug` before `test` to see the initial estimates, observed sample times and changes in the plan.

### First runs

By default, Ramjet can resize a large workload as the first results arrive. It samples up to 128 actual tests across the run, distributed in proportion to test class size. To qualify, a pooled file must span multiple shards and have at least 2,048 unknown cases covering at least half its pooled selection. Isolated and subprocess tests keep their normal scheduling. Either form of `--max-containers`, including zero, bypasses sampling.

Ramjet excludes each process's first case from its estimate to reduce device initialization bias. It counts up to ten seconds of test execution per process, including elapsed time in a running case. It increases the estimate only if the sampled work exceeds twice the initial guess and the median case exceeds the guess in a majority of sample processes. This guards against a few expensive cases making an entire file look slow.

The planner sizes the remaining tests using the same price and time rules. When late samples could still change a large plan, Ramjet sends half the shards first and checks again within ten seconds. If progress reports are missing, it releases all remaining work after 45 seconds from dispatch or the estimated startup plus 20 seconds, whichever is longer. Only unsent tests move. Sampled cases contribute to the same results and timing upload as other cases. Sampling adds startup time and can miss rare slow cases.

### Shared test timings

Ramjet reads timings from the `ramjet-timings` Modal Volume v2 in your workspace and environment while it collects tests. It uses the median of the ten most recent successful runs of each test on the same machine profile, or all available runs if there are fewer than ten. The profile includes GPU type and count, CPU cores, host memory, process slots and threads. Tests running alone have separate history from tests sharing a container.

Ramjet matches the test file's contents and execution mode. If a case has no successful timing, it can reuse the duration of a previous skip on that profile. Otherwise it tries one other single-GPU profile with matching CPU, memory and threads. If the file changed, it can then use the latest earlier revision with a passing time for that exact test ID, file path, machine profile and execution mode. An older revision only informs the matching case. Ramjet uses the current file's median for remaining unknowns only if it knows at least five cases and at least half of the eligible cases in the same pool. This keeps a focused run of a few expensive tests from distorting the estimate for a whole file.

With no usable history, Ramjet estimates `min(0.1, 8 / sqrt(N))` seconds per unknown case, where N is the number selected in the file. File and subprocess startup costs are separate. Debug logs show how many cases used each estimate.

After execution the driver uploads one compressed JSON file containing hashed test IDs, file fingerprints, execution settings and elapsed milliseconds. It records single-attempt passes and skips separately, rounding durations below 1 ms up to 1 ms. It ignores retries, ambiguous results and failed shards. Timings never change which tests run. Listing only reads history. A missing or unavailable store never prevents a test from running.

Each run writes a unique file without overwriting anyone else's data. An upload retry reuses the same bytes and run ID. During collection the planner combines verified snapshots with up to 128 recent files (32 MiB) per profile. It counts each run only once per test, including when two drivers publish overlapping snapshots in reverse order.

The Modal Dict `ramjet-timings-maintenance` lets one active driver per profile start a merge in each 15-minute window. A merge reads up to 256 incoming files (32 MiB) in parallel. Large snapshots split across files. The driver verifies every part before retiring the files it merged. A later run can pick up unfinished work. No scheduled service is required.

Samples expire after 30 days even if nobody runs maintenance. Active drivers remove old files and enforce a soft 1 GiB storage budget. Storage pressure can evict older data sooner. Files can remain on the Volume while the workspace is idle.
