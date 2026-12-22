"""Render the publication tree from the Verso intermediate files."""
from pathlib import Path
import re
import shutil
import sys


def render(source, target):
    source = Path(source)
    if source.suffix not in {".html", ".json", ".js", ".map"}:
        return shutil.copyfile(source, target)

    text = source.read_text()
    if source.suffix == ".map":
        # Normalize punctuation in the embedded source comments.
        text = text.replace(chr(0x2014), "-")
    elif source.name == "search-highlight.js":
        # Treat the entire range of typographic dashes as word separators.
        text = text.replace(chr(0x2014), r"\u2010-\u2015")
    else:
        # Use the same short type name in the previews as in the listings.
        text = re.sub(r"\bDLDS\.(?=Package\b)", "", text)

    if source.suffix == ".html":
        # Verso emits section links even when the page heading lacks an ID.
        section = re.search(r'find/\?domain=Verso\.Genre\.Manual\.section&amp;name=([\w-]+)"', text)
        if section and f'id="{section[1]}"' not in text:
            text = text.replace("<h1>", f'<h1 id="{section[1]}">', 1)

    Path(target).write_text(text)
    return target


if __name__ == "__main__":
    shutil.copytree(sys.argv[1], sys.argv[2], copy_function=render)
