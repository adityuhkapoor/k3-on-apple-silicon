# Coordinator process-scan correction

The coordinator previously classified any process whose rendered command line
contained `benchmark_` as a K3 competitor. A live Fable process embeds the
controller prompt in its command line, so that prompt text triggered a false
postflight contamination during the route-reuse A/B attempt.

The scanner now parses argv and recognizes only actual warm-server,
coordinator, and repository benchmark script tokens. Shell wrappers are
ignored as wrappers; their real child process is scanned separately. Regression
tests cover a Fable-like prompt and a `zsh -c` wrapper containing benchmark
text, confirming both are ignored while a real `warm_server.py` process is
retained.

Validation: 13 coordinator tests passed. The affected hardware run remains
invalid/incomplete because the controller process simultaneously drove swap
from roughly 8.6 GiB to 15.4 GiB; no throughput or exactness claim is made.
