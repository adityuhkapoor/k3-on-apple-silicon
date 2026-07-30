# Direct MLX ingestion validation

Build and install into the project environment:

```sh
cd native/external_expert_reader
CMAKE_ARGS="-DPython_EXECUTABLE=$PWD/../../.venv312/bin/python -DPython_ROOT_DIR=$PWD/../../.venv312" \
  PATH="$PWD/../../.venv312/bin:$PATH" \
  ../../.venv312/bin/python setup.py build_ext --inplace -j8
cd ../..
.venv312/bin/python -m pip install --no-build-isolation -e native/external_expert_reader
```

Run the independent correctness, concurrency, error, lifetime, and leak suite:

```sh
PYTHONPATH=k3_probe .venv312/bin/python -m pytest -q \
  k3_probe/tests/test_external_expert_reader.py
K3_EXPENSIVE_EXTERNAL_EXPERT_TESTS=1 PYTHONPATH=k3_probe \
  .venv312/bin/python -m pytest -q \
  k3_probe/tests/test_external_expert_reader.py
```

Run the page-cache-hot micro A/B:

```sh
PYTHONPATH=k3_probe .venv312/bin/python \
  k3_probe/benchmark_external_expert_ingestion.py \
  --warmup-pairs 2 --iterations 10 \
  --json benchmark_results/external_expert_ingestion_micro.json
```

Run `warm_server.py`, then execute the interleaved full-depth gate:

```sh
PYTHONPATH=k3_probe .venv312/bin/python \
  k3_probe/validate_external_expert_ingestion_full_depth.py --pairs 6
```

The full-depth validator resets attention before every run and requires exact
equality of final-logit SHA-256, routes, predicted token, and final hidden
norm. Pair order alternates production/external and external/production.
Native counters must finish with zero checked-out bytes, zero copied arrays,
and at most 16 retained buffers (280,756,224 bytes).
