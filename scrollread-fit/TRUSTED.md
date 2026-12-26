# Load the checked PHerc1447 comparator

Use a trusted CPython 3.12 environment, trusted Git executable and the CPU packages listed in `requirements.txt`. Supply an existing clean [scrollread checkout](https://github.com/phantom755/scrollread/tree/f167a1db886796084370361e2ea4011c3ff731ba) separately. Keep that checkout outside the driver folder and off Python's search path. The loader makes no network requests and does not execute the external CLI.

```python
from pathlib import Path
from trusted import import_pinned

move, scan = import_pinned(Path("../scrollread"))
assert move.Files is scan.Files
```

The loader accepts an ordinary, complete Git checkout with a local `.git` directory. It rejects a different HEAD, staged changes, modified tracked files, links and extra files including bytecode and extension modules. LF and CRLF text are equivalent for the source checks. The loader checks five files with SHA-256 and executes only verified package, scan and move bytes in a fresh package with an empty search path. This is a source-integrity check with a trusted local Python, Git and dependency environment. It does not sandbox an attacker-controlled machine.

For the synthetic checks, set `SCROLLREAD_CHECKOUT` to the external checkout directory, then run `python -B -s test_trusted.py -v` beside the loader. Without that variable the real checkout tests are skipped. No CT, scan requests, model fit or GPU is needed. The packed mirror driver may separately require requests and google-crc32c. The tested Windows wheel reports distribution version 2.16.0 and runtime version 2.16.0+cpu. Use explicit CPU device selection in the calling driver.
