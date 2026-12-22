import Atlas.Chapter0
import Atlas.Chapter1
import Atlas.Chapter2
import Atlas.Chapter3
import Atlas.Chapter4
import VersoBlueprint.Commands.Graph
import VersoBlueprint.Commands.Summary

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Deduction graphs" =>

The definitions and theorems of the Lean development, arranged by chapter and section of the thesis. Each entry gives its reference in the thesis, its statement in Lean, the axioms it depends on and a link to its source. The Summary lists all entries, and the Dependency graph shows which entries use which.

{include 0 Atlas.Chapter0}
{include 0 Atlas.Chapter1}
{include 0 Atlas.Chapter2}
{include 0 Atlas.Chapter3}
{include 0 Atlas.Chapter4}

{blueprint_summary}

{blueprint_graph}
