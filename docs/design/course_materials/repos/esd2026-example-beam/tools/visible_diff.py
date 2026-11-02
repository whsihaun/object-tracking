#!/usr/bin/env python3
"""Words that disappeared from the VISIBLE text of a Markdown file.

    python3 tools/visible_diff.py report/report.md            # vs the last commit
    python3 tools/visible_diff.py old.md new.md

HTML comments (<!-- ... -->) do not render. An unclosed or misplaced comment
can swallow a sentence while every other check still passes (Day 22). This
tool strips comments from both versions and lists the words that are no longer
visible, so a reviewer can confirm each removal was intended.
"""

import collections
import re
import subprocess
import sys

COMMENT = re.compile(r"<!--.*?(-->|\Z)", re.S)
WORD = re.compile(r"[\w.%±]+", re.U)


def visible_words(text):
    return collections.Counter(WORD.findall(COMMENT.sub(" ", text)))


def main(argv):
    if len(argv) == 2:
        new_path = argv[1]
        old = subprocess.run(["git", "show", f"HEAD:{new_path}"], capture_output=True, text=True, check=True).stdout
        with open(new_path) as f:
            new = f.read()
    elif len(argv) == 3:
        with open(argv[1]) as f:
            old = f.read()
        with open(argv[2]) as f:
            new = f.read()
    else:
        print(__doc__)
        return 2
    lost = visible_words(old) - visible_words(new)
    gained = visible_words(new) - visible_words(old)
    print(f"visible words removed: {sum(lost.values())}, added: {sum(gained.values())}")
    for w, n in sorted(lost.items()):
        print(f"  - {w}" + (f" x{n}" if n > 1 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
