"""Run each ```python block of a Markdown file, in order, in one namespace.

A later block can use names from an earlier block, as a reader does.
Blocks in other languages (bash, text) are listed and skipped.
Run with ``python -I`` so ``import freshdata`` loads the installed wheel, not src/.

    python -I scripts/check_readme_blocks.py README.md
"""

from __future__ import annotations

import pathlib
import re
import sys

FENCE = re.compile(r"^```(\w*)\n(.*?)^```", re.DOTALL | re.MULTILINE)


def main(path: str) -> int:
    text = pathlib.Path(path).read_text(encoding="utf-8")
    namespace: dict[str, object] = {"__name__": "__main__"}
    ran = 0
    for block in FENCE.finditer(text):
        line = text.count("\n", 0, block.start()) + 1
        if block.group(1) != "python":
            print(f"skip {path}:{line} ({block.group(1) or 'no language'})")
            continue
        print(f"run  {path}:{line}")
        # Pad with newlines so traceback line numbers are README line numbers.
        exec(compile("\n" * line + block.group(2), path, "exec"), namespace)
        ran += 1
    if not ran:
        print(f"error: {path} has no ```python blocks", file=sys.stderr)
        return 1
    print(f"ok: {ran} python block(s) ran")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "README.md"))
