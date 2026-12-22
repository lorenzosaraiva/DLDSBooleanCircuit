import Atlas.Chapter0
import Atlas.Chapter1
import Atlas.Chapter2
import Atlas.Chapter3
import Atlas.Chapter4
import Atlas.Dependencies
import VersoBlueprint.Commands.Graph
import VersoBlueprint.Commands.Summary

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

set_option maxHeartbeats 1600000
run_cmd Atlas.collectDependencies

#doc (Manual) "Deduction graphs" =>

The definitions and theorems of the thesis, arranged by its chapters and sections. Each entry states a result in words, as in the thesis, followed by its Lean declarations with their axioms and links to the source. The Summary lists all entries, and the Dependency graph shows which entries use which.

{include 0 Atlas.Chapter0}
{include 0 Atlas.Chapter1}
{include 0 Atlas.Chapter2}
{include 0 Atlas.Chapter3}
{include 0 Atlas.Chapter4}

{blueprint_summary}

{blueprint_graph}
