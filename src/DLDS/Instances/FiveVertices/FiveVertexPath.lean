import DLDS.Instances.FiveVertices.Inputs
import DLDS.Compression.ContractionScan.Instances

namespace DLDS.Instances.FiveVertexPath
open DLDS.NonHamiltonicity DLDS.NonHamiltonicity.HamiltonianContext.Positional
open private no_cycle_of_registered_derivation from DLDS.Compression.ContractionScan.Instances

def sourceData : SourceGraphData := GraphProof.PathGraph.source 5
def tree := DLDS.NonHamiltonicity.tree (fun u v => decide (sourceEdge sourceData u v)) sourceData.n
private def contextFormula0 := Formula.atom "X1v5"
private def contextFormula1 := Formula.atom "q"
private def contextFormula2 := Formula.implication contextFormula0 contextFormula1
private def contextFormula3 := Formula.atom "X1v4"
private def contextFormula4 := Formula.implication contextFormula3 contextFormula1
private def contextFormula5 := Formula.atom "X1v3"
private def contextFormula6 := Formula.implication contextFormula5 contextFormula1
private def contextFormula7 := Formula.atom "X1v2"
private def contextFormula8 := Formula.implication contextFormula7 contextFormula1
private def contextFormula9 := Formula.atom "X1v1"
private def contextFormula10 := Formula.implication contextFormula9 contextFormula1
private def contextFormula11 := Formula.atom "ORX1"
private def contextFormula12 := Formula.implication contextFormula11 contextFormula1
private def contextFormula13 := Formula.implication contextFormula10 contextFormula12
private def contextFormula14 := Formula.implication contextFormula8 contextFormula13
private def contextFormula15 := Formula.implication contextFormula6 contextFormula14
private def contextFormula16 := Formula.implication contextFormula4 contextFormula15
private def contextFormula17 := Formula.implication contextFormula2 contextFormula16
private def contextFormula18 := Formula.atom "X2v5"
private def contextFormula19 := Formula.implication contextFormula18 contextFormula1
private def contextFormula20 := Formula.atom "X2v4"
private def contextFormula21 := Formula.implication contextFormula20 contextFormula1
private def contextFormula22 := Formula.atom "X2v3"
private def contextFormula23 := Formula.implication contextFormula22 contextFormula1
private def contextFormula24 := Formula.atom "X2v2"
private def contextFormula25 := Formula.implication contextFormula24 contextFormula1
private def contextFormula26 := Formula.atom "X2v1"
private def contextFormula27 := Formula.implication contextFormula26 contextFormula1
private def contextFormula28 := Formula.atom "ORX2"
private def contextFormula29 := Formula.implication contextFormula28 contextFormula1
private def contextFormula30 := Formula.implication contextFormula27 contextFormula29
private def contextFormula31 := Formula.implication contextFormula25 contextFormula30
private def contextFormula32 := Formula.implication contextFormula23 contextFormula31
private def contextFormula33 := Formula.implication contextFormula21 contextFormula32
private def contextFormula34 := Formula.implication contextFormula19 contextFormula33
private def contextFormula35 := Formula.implication contextFormula0 contextFormula19
private def contextFormula36 := Formula.atom "X3v5"
private def contextFormula37 := Formula.implication contextFormula36 contextFormula1
private def contextFormula38 := Formula.atom "X3v4"
private def contextFormula39 := Formula.implication contextFormula38 contextFormula1
private def contextFormula40 := Formula.atom "X3v3"
private def contextFormula41 := Formula.implication contextFormula40 contextFormula1
private def contextFormula42 := Formula.atom "X3v2"
private def contextFormula43 := Formula.implication contextFormula42 contextFormula1
private def contextFormula44 := Formula.atom "X3v1"
private def contextFormula45 := Formula.implication contextFormula44 contextFormula1
private def contextFormula46 := Formula.atom "ORX3"
private def contextFormula47 := Formula.implication contextFormula46 contextFormula1
private def contextFormula48 := Formula.implication contextFormula45 contextFormula47
private def contextFormula49 := Formula.implication contextFormula43 contextFormula48
private def contextFormula50 := Formula.implication contextFormula41 contextFormula49
private def contextFormula51 := Formula.implication contextFormula39 contextFormula50
private def contextFormula52 := Formula.implication contextFormula37 contextFormula51
private def contextFormula53 := Formula.implication contextFormula0 contextFormula37
private def contextFormula54 := Formula.implication contextFormula20 contextFormula39
private def contextFormula55 := Formula.atom "X4v5"
private def contextFormula56 := Formula.implication contextFormula55 contextFormula1
private def contextFormula57 := Formula.atom "X4v4"
private def contextFormula58 := Formula.implication contextFormula57 contextFormula1
private def contextFormula59 := Formula.atom "X4v3"
private def contextFormula60 := Formula.implication contextFormula59 contextFormula1
private def contextFormula61 := Formula.atom "X4v2"
private def contextFormula62 := Formula.implication contextFormula61 contextFormula1
private def contextFormula63 := Formula.atom "X4v1"
private def contextFormula64 := Formula.implication contextFormula63 contextFormula1
private def contextFormula65 := Formula.atom "ORX4"
private def contextFormula66 := Formula.implication contextFormula65 contextFormula1
private def contextFormula67 := Formula.implication contextFormula64 contextFormula66
private def contextFormula68 := Formula.implication contextFormula62 contextFormula67
private def contextFormula69 := Formula.implication contextFormula60 contextFormula68
private def contextFormula70 := Formula.implication contextFormula58 contextFormula69
private def contextFormula71 := Formula.implication contextFormula56 contextFormula70
private def contextFormula72 := Formula.implication contextFormula0 contextFormula56
private def contextFormula73 := Formula.implication contextFormula20 contextFormula58
private def contextFormula74 := Formula.implication contextFormula40 contextFormula60
private def contextFormula75 := Formula.atom "X5v5"
private def contextFormula76 := Formula.implication contextFormula75 contextFormula1
private def contextFormula77 := Formula.atom "X5v4"
private def contextFormula78 := Formula.implication contextFormula77 contextFormula1
private def contextFormula79 := Formula.atom "X5v3"
private def contextFormula80 := Formula.implication contextFormula79 contextFormula1
private def contextFormula81 := Formula.atom "X5v2"
private def contextFormula82 := Formula.implication contextFormula81 contextFormula1
private def contextFormula83 := Formula.atom "X5v1"
private def contextFormula84 := Formula.implication contextFormula83 contextFormula1
private def contextFormula85 := Formula.atom "ORX5"
private def contextFormula86 := Formula.implication contextFormula85 contextFormula1
private def contextFormula87 := Formula.implication contextFormula84 contextFormula86
private def contextFormula88 := Formula.implication contextFormula82 contextFormula87
private def contextFormula89 := Formula.implication contextFormula80 contextFormula88
private def contextFormula90 := Formula.implication contextFormula78 contextFormula89
private def contextFormula91 := Formula.implication contextFormula76 contextFormula90
private def contextFormula92 := Formula.implication contextFormula0 contextFormula76
private def contextFormula93 := Formula.implication contextFormula20 contextFormula78
private def contextFormula94 := Formula.implication contextFormula40 contextFormula80
private def contextFormula95 := Formula.implication contextFormula61 contextFormula82
private def contextFormula96 := Formula.atom "X6v5"
private def contextFormula97 := Formula.implication contextFormula96 contextFormula1
private def contextFormula98 := Formula.implication contextFormula83 contextFormula97
private def contextFormula99 := Formula.implication contextFormula0 contextFormula96
private def contextFormula100 := Formula.implication contextFormula40 contextFormula64
private def contextFormula101 := Formula.implication contextFormula20 contextFormula43
private def contextFormula102 := Formula.implication contextFormula20 contextFormula45
private def contextFormula103 := Formula.implication contextFormula0 contextFormula23
private def contextFormula104 := Formula.implication contextFormula0 contextFormula25
private def contextFormula105 := Formula.implication contextFormula0 contextFormula27
private def contextFormula106 := Formula.implication contextFormula18 contextFormula37
private def contextFormula107 := Formula.implication contextFormula3 contextFormula39
private def contextFormula108 := Formula.implication contextFormula18 contextFormula41
private def contextFormula109 := Formula.implication contextFormula18 contextFormula43
private def contextFormula110 := Formula.implication contextFormula18 contextFormula45
private def contextFormula111 := Formula.implication contextFormula3 contextFormula21
private def contextFormula112 := Formula.implication contextFormula22 contextFormula37
private def contextFormula113 := Formula.implication contextFormula22 contextFormula41
private def contextFormula114 := Formula.implication contextFormula42 contextFormula56
private def contextFormula115 := Formula.implication contextFormula3 contextFormula58
private def contextFormula116 := Formula.implication contextFormula22 contextFormula60
private def contextFormula117 := Formula.implication contextFormula42 contextFormula62
private def contextFormula118 := Formula.implication contextFormula63 contextFormula76
private def contextFormula119 := Formula.implication contextFormula3 contextFormula78
private def contextFormula120 := Formula.implication contextFormula22 contextFormula80
private def contextFormula121 := Formula.implication contextFormula42 contextFormula82
private def contextFormula122 := Formula.implication contextFormula63 contextFormula84
private def contextFormula123 := Formula.implication contextFormula22 contextFormula45
private def contextFormula124 := Formula.implication contextFormula3 contextFormula25
private def contextFormula125 := Formula.implication contextFormula3 contextFormula27
private def contextFormula126 := Formula.implication contextFormula5 contextFormula19
private def contextFormula127 := Formula.implication contextFormula36 contextFormula56
private def contextFormula128 := Formula.implication contextFormula5 contextFormula60
private def contextFormula129 := Formula.implication contextFormula36 contextFormula62
private def contextFormula130 := Formula.implication contextFormula36 contextFormula64
private def contextFormula131 := Formula.implication contextFormula5 contextFormula41
private def contextFormula132 := Formula.implication contextFormula5 contextFormula23
private def contextFormula133 := Formula.implication contextFormula24 contextFormula37
private def contextFormula134 := Formula.implication contextFormula24 contextFormula39
private def contextFormula135 := Formula.implication contextFormula24 contextFormula43
private def contextFormula136 := Formula.implication contextFormula44 contextFormula56
private def contextFormula137 := Formula.implication contextFormula44 contextFormula58
private def contextFormula138 := Formula.implication contextFormula24 contextFormula62
private def contextFormula139 := Formula.implication contextFormula44 contextFormula64
private def contextFormula140 := Formula.implication contextFormula5 contextFormula27
private def contextFormula141 := Formula.implication contextFormula7 contextFormula19
private def contextFormula142 := Formula.implication contextFormula7 contextFormula21
private def contextFormula143 := Formula.implication contextFormula55 contextFormula76
private def contextFormula144 := Formula.implication contextFormula38 contextFormula78
private def contextFormula145 := Formula.implication contextFormula7 contextFormula82
private def contextFormula146 := Formula.implication contextFormula55 contextFormula84
private def contextFormula147 := Formula.implication contextFormula38 contextFormula58
private def contextFormula148 := Formula.implication contextFormula7 contextFormula62
private def contextFormula149 := Formula.implication contextFormula38 contextFormula64
private def contextFormula150 := Formula.implication contextFormula7 contextFormula43
private def contextFormula151 := Formula.implication contextFormula7 contextFormula25
private def contextFormula152 := Formula.implication contextFormula26 contextFormula37
private def contextFormula153 := Formula.implication contextFormula26 contextFormula39
private def contextFormula154 := Formula.implication contextFormula26 contextFormula41
private def contextFormula155 := Formula.implication contextFormula26 contextFormula45
private def contextFormula156 := Formula.implication contextFormula9 contextFormula19
private def contextFormula157 := Formula.implication contextFormula9 contextFormula21
private def contextFormula158 := Formula.implication contextFormula9 contextFormula23
private def contextFormula159 := Formula.implication contextFormula40 contextFormula56
private def contextFormula160 := Formula.atom "X6v1"
private def contextFormula161 := Formula.implication contextFormula160 contextFormula1
private def contextFormula162 := Formula.implication contextFormula75 contextFormula161
private def contextFormula163 := Formula.implication contextFormula9 contextFormula160
private def contextFormula164 := Formula.implication contextFormula57 contextFormula78
private def contextFormula165 := Formula.implication contextFormula24 contextFormula82
private def contextFormula166 := Formula.implication contextFormula9 contextFormula84
private def contextFormula167 := Formula.implication contextFormula9 contextFormula64
private def contextFormula168 := Formula.implication contextFormula9 contextFormula45
private def contextFormula169 := Formula.implication contextFormula9 contextFormula27

def context : List Formula :=
  [contextFormula17, contextFormula34, contextFormula35, contextFormula52, contextFormula53, contextFormula54, contextFormula71, contextFormula72] ++
  [contextFormula73, contextFormula74, contextFormula91, contextFormula92, contextFormula93, contextFormula94, contextFormula95, contextFormula98] ++
  [contextFormula99, contextFormula85, contextFormula100, contextFormula65, contextFormula101, contextFormula102, contextFormula46, contextFormula103] ++
  [contextFormula104, contextFormula105, contextFormula28, contextFormula106, contextFormula107, contextFormula108, contextFormula109, contextFormula110] ++
  [contextFormula111, contextFormula112, contextFormula113, contextFormula114, contextFormula115, contextFormula116, contextFormula117, contextFormula118] ++
  [contextFormula119, contextFormula120, contextFormula121, contextFormula122, contextFormula123, contextFormula124, contextFormula125, contextFormula126] ++
  [contextFormula127, contextFormula128, contextFormula129, contextFormula130, contextFormula131, contextFormula132, contextFormula133, contextFormula134] ++
  [contextFormula135, contextFormula136, contextFormula137, contextFormula138, contextFormula139, contextFormula140, contextFormula141, contextFormula142] ++
  [contextFormula143, contextFormula144, contextFormula145, contextFormula146, contextFormula147, contextFormula148, contextFormula149, contextFormula150] ++
  [contextFormula151, contextFormula152, contextFormula153, contextFormula154, contextFormula155, contextFormula156, contextFormula157, contextFormula158] ++
  [contextFormula159, contextFormula162, contextFormula163, contextFormula164, contextFormula165, contextFormula166, contextFormula167, contextFormula168] ++
  [contextFormula169, contextFormula11]
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
namespace Guarded
theorem source_checked : graphCheckB sourceData = true := by native_decide
theorem formed : tree.wellFormedB = true := by native_decide
theorem closed : tree.dependencies = [] := by native_decide
theorem goal_eq : tree.conclusion = chain context (q canonicalNames) := by native_decide
end Guarded

def compressedGraph : _root_.Graph := DLDS.Compression.compress tree

theorem compressed_valid : DLDS.Flow.Valid compressedGraph :=
  (DLDS.Compression.compress_valid tree Guarded.formed Guarded.closed).1

theorem no_hamiltonian_cycle : ¬HasHamiltonianCycle (formalGraph sourceData Guarded.source_checked) := by
  obtain ⟨v, hr, hf⟩ := (DLDS.Compression.compress_valid tree Guarded.formed Guarded.closed).2
  have derivation := (DLDS.Flow.main compressedGraph ⟨compressedGraph,[]⟩).2.2.2.1
    compressed_valid v hr.1 (List.isEmpty_iff.mpr hr.2)
  rw [hf, Guarded.goal_eq] at derivation
  apply no_cycle_of_registered_derivation _ Guarded.source_checked context _ derivation
  simp only [context, List.all_append, Bool.and_eq_true]
  repeat' apply And.intro
  all_goals decide_cbv
end DLDS.Instances.FiveVertexPath
