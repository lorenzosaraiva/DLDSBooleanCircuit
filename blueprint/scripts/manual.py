import json
import re
import sys
from pathlib import Path

SOURCE_BASE = "https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/"


def write_document(path, imports, title, body, setup=()):
    lines = [f"import {module}" for module in imports] + [
        "",
        "open Verso.Genre Verso.Genre.Manual Informal",
        "set_option maxRecDepth 32768",
        "",
        *setup,
        f'#doc (Manual) "{title}" =>',
        "",
        *body,
    ]
    text = "\n".join(lines).rstrip() + "\n"
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def listing(entry):
    name = entry["name"]
    path = "src/" + entry["module"].replace(".", "/") + ".lean"
    statement = entry["statement"]
    axioms = ", ".join(f"`{a}`" for a in entry["axioms"]) or "none"
    return [
        f"`{name}`",
        "",
        "```",
        (" " if statement.startswith("@") else "") + statement,
        "```",
        "",
        f"Axioms: {axioms}.",
        "",
        f'[Lean source]({SOURCE_BASE}{path}#L{entry["line"]})',
        "",
    ]


MATH = re.compile(r"\$([^$]+)\$|\\\[(.*?)\\\]")
SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def inline(text):
    def formula(match):
        tex = (match[1] or match[2]).strip()
        tex = tex.replace(r"\imply", r"\supset").replace(r"\Flow", r"\mathrm{Flow}")
        tex = tex.replace(r"\Mimp", r"\mathsf{M}_{\supset}")
        return ("$" if match[1] else "$$") + "`" + tex + "`"

    text = re.sub(r"\*([a-z][^*]+)\*", r"_\1_", text)
    return MATH.sub(formula, text)


def plain_heading(text):
    # Summary and graph labels are plain text.
    return re.sub(r"_\{?([0-9,]+)\}?", lambda m: m[1].translate(SUBSCRIPTS),
                  text.replace("$", ""))


def result(block):
    entries = block["entries"]
    names = ", ".join(entry["name"] for entry in entries)
    label = plain_heading(block["heading"])
    lines = [
        f':::{entries[0]["kind"]} "{label}" (lean := "{names}")',
        "*" + inline(block["heading"]) + "*",
        "",
    ]
    for line in block["text"].splitlines():
        item = re.match(r"^\((\d+)\) (.*)", line)
        if item:
            lines.append(f"{item[1]}. {inline(item[2])}")
        else:
            if lines[-1]:
                lines.append("")
            lines.extend([inline(line), ""])
    if lines[-1]:
        lines.append("")
    if block["proofIdea"]:
        lines.extend(["*Proof idea.* " + inline(block["proofIdea"]), ""])
    for entry in entries:
        lines.extend(listing(entry))
    return lines + [":::", ""]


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
            entries = [d for block in section["blocks"] for d in block["entries"]]
            imports = ["Verso", "VersoManual", "VersoBlueprint"]
            imports.extend(sorted({entry["module"] for entry in entries}))
            body = ["%%%", "number := false", "%%%", ""]
            for block in section["blocks"]:
                body.extend(result(block))
            # The three expanded statements of Theorem 3.16 share one directive.
            setup = ["set_option maxHeartbeats 1600000", ""] if section["number"] == "3.7" else []
            write_document(base / f"{part}.lean", imports, section["title"], body, setup)

        chapters.append(f"Atlas.Chapter{i}")
        write_document(base / f"Chapter{i}.lean", parts, chapter["title"],
                       [chapter["introduction"], "", *includes(parts)])

    imports = chapters + ["Atlas.Dependencies", "VersoBlueprint.Commands.Graph", "VersoBlueprint.Commands.Summary"]
    body = [data["introduction"], "", *includes(chapters),
            "", "{blueprint_summary}", "", "{blueprint_graph}"]
    write_document(base / "Blueprint.lean", imports, "Deduction graphs", body,
                   setup=["set_option maxHeartbeats 1600000", "run_cmd Atlas.collectDependencies", ""])


if __name__ == "__main__":
    generate(sys.argv[1])
