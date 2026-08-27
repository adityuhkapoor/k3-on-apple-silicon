# Privacy guard

This repository carries versioned Git hooks that fail closed when personal
identifiers enter staged content or an outgoing tree. The guard blocks the
known username, email fragment, local hostname, private project path, and
absolute home-directory path associated with the original research checkout.

Enable the hooks in a clone with:

```bash
git config core.hooksPath .githooks
```

The pre-commit hook scans staged blobs. The pre-push hook scans the complete
tree for each outgoing ref, including files unchanged by the latest commit.
This is intentionally a local guard; GitHub branch protection and a clean
release-export review remain necessary for public publication.
