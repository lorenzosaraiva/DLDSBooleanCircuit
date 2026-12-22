import hashlib
import json
import sys
from pathlib import Path

SOURCE_BASE = "https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/"


def write_document(path, imports, title, body):
    lines = [f"import {module}" for module in imports] + [
        "",
        "open Verso.Genre Verso.Genre.Manual Informal",
        "set_option maxRecDepth 32768",
        "",
        f'#doc (Manual) "{title}" =>',
        "",
        *body,
    ]
    text = "\n".join(lines).rstrip() + "\n"
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def listing(entry):
    name = entry["name"]
    label = "d-" + hashlib.sha256(name.encode()).hexdigest()[:16]
    path = "src/" + entry["module"].replace(".", "/") + ".lean"
    statement = entry["statement"]
    axioms = ", ".join(f"`{a}`" for a in entry["axioms"]) or "none"
    return [
        f':::{entry["kind"]} "{label}" (lean := "{name}")',
        (entry["number"] + " " + entry["title"]).strip(),
        "",
        f"`{name}`",
        "",
        "```",
        (" " if statement.startswith("@") else "") + statement,
        "```",
        "",
        f"Axioms: {axioms}.",
        "",
        f'[Lean source]({SOURCE_BASE}{path}#L{entry["line"]})',
        ":::",
        "",
    ]


def includes(modules):
    return [f"{{include 0 {module}}}" for module in modules]


def generate(dest):
    base = Path(dest)
    base.mkdir(exist_ok=True, parents=True)
    data = json.loads((base.parent / "thesis-map.json").read_text())
    chapters = []
    for i, chapter in enumerate(data["chapters"]):
        parts = []
        for j, section in enumerate(chapter["sections"]):
            part = f"Part{i}_{j}"
            parts.append(f"Atlas.{part}")
            entries = section["entries"]
            imports = ["Verso", "VersoManual", "VersoBlueprint"]
            imports.extend(sorted({entry["module"] for entry in entries}))
            body = ["%%%", "number := false", "%%%", ""]
            for entry in entries:
                body.extend(listing(entry))
            write_document(base / f"{part}.lean", imports, section["title"], body)

        chapters.append(f"Atlas.Chapter{i}")
        write_document(base / f"Chapter{i}.lean", parts, chapter["title"],
                       [chapter["introduction"], "", *includes(parts)])

    imports = chapters + ["VersoBlueprint.Commands.Graph", "VersoBlueprint.Commands.Summary"]
    body = [data["introduction"], "", *includes(chapters),
            "", "{blueprint_summary}", "", "{blueprint_graph}"]
    write_document(base / "Blueprint.lean", imports, "Deduction graphs", body)


if __name__ == "__main__":
    generate(sys.argv[1])
