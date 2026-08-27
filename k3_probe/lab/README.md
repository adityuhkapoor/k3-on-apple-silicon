# K3 verifier laboratory

This package is the model-free trust boundary for candidate experiments. It
does not change inference or enable a candidate by default.

Implemented and tested:

- closed, content-addressed manifests and enforced promotion stages;
- append-only evidence records with hash chaining and verifier callbacks;
- typed, verifier-scheduled raw events with exact chunk sizes and byte caps;
- terminal collector aborts on protocol, framing, timeout, or identity failure;
- inherited `socketpair` worker launcher with minimal environment, process
  identity checks, bounded frames, and terminate/reap handling;
- request/descriptor binding and consecutive-token coverage checks;
- a model-free `verify_runtime --protocol-self-test` command.

The real command is intentionally fail-closed. It returns `UNMEASURED` until
the sealed oracle/golden ceremonies, independently attested OS/VM isolation,
and a production Ed25519 backend are installed. Local HMAC signing is only a
test/trusted-storage provider and cannot represent promotion-isolated evidence.

Run the current model-free validation with:

```text
.venv312/bin/pytest -q k3_probe/tests/lab
.venv312/bin/python -m k3_probe.lab.verify_runtime --protocol-self-test
```
