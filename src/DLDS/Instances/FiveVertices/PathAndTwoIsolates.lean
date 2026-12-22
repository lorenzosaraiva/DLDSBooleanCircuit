import DLDS.Instances.FiveVertices.Inputs
import DLDS.Compression.ContractionScan.Instances

namespace DLDS.Instances.PathAndTwoIsolates
open DLDS.NonHamiltonicity DLDS.NonHamiltonicity.HamiltonianContext.Positional
open private no_cycle_of_registered_derivation from DLDS.Compression.ContractionScan.Instances

def sourceData : SourceGraphData := FiveVertices.pathAndTwoIsolates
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
private def contextFormula36 := Formula.implication contextFormula0 contextFormula21
private def contextFormula37 := Formula.implication contextFormula0 contextFormula23
private def contextFormula38 := Formula.implication contextFormula0 contextFormula25
private def contextFormula39 := Formula.implication contextFormula0 contextFormula27
private def contextFormula40 := Formula.implication contextFormula3 contextFormula19
private def contextFormula41 := Formula.implication contextFormula3 contextFormula21
private def contextFormula42 := Formula.implication contextFormula3 contextFormula23
private def contextFormula43 := Formula.implication contextFormula3 contextFormula25
private def contextFormula44 := Formula.implication contextFormula3 contextFormula27
private def contextFormula45 := Formula.implication contextFormula5 contextFormula19
private def contextFormula46 := Formula.implication contextFormula5 contextFormula21
private def contextFormula47 := Formula.implication contextFormula5 contextFormula23
private def contextFormula48 := Formula.atom "X3v5"
private def contextFormula49 := Formula.implication contextFormula48 contextFormula1
private def contextFormula50 := Formula.atom "X3v4"
private def contextFormula51 := Formula.implication contextFormula50 contextFormula1
private def contextFormula52 := Formula.atom "X3v3"
private def contextFormula53 := Formula.implication contextFormula52 contextFormula1
private def contextFormula54 := Formula.atom "X3v2"
private def contextFormula55 := Formula.implication contextFormula54 contextFormula1
private def contextFormula56 := Formula.atom "X3v1"
private def contextFormula57 := Formula.implication contextFormula56 contextFormula1
private def contextFormula58 := Formula.atom "ORX3"
private def contextFormula59 := Formula.implication contextFormula58 contextFormula1
private def contextFormula60 := Formula.implication contextFormula57 contextFormula59
private def contextFormula61 := Formula.implication contextFormula55 contextFormula60
private def contextFormula62 := Formula.implication contextFormula53 contextFormula61
private def contextFormula63 := Formula.implication contextFormula51 contextFormula62
private def contextFormula64 := Formula.implication contextFormula49 contextFormula63
private def contextFormula65 := Formula.implication contextFormula24 contextFormula49
private def contextFormula66 := Formula.implication contextFormula24 contextFormula51
private def contextFormula67 := Formula.implication contextFormula5 contextFormula53
private def contextFormula68 := Formula.implication contextFormula24 contextFormula55
private def contextFormula69 := Formula.atom "X4v5"
private def contextFormula70 := Formula.implication contextFormula69 contextFormula1
private def contextFormula71 := Formula.atom "X4v4"
private def contextFormula72 := Formula.implication contextFormula71 contextFormula1
private def contextFormula73 := Formula.atom "X4v3"
private def contextFormula74 := Formula.implication contextFormula73 contextFormula1
private def contextFormula75 := Formula.atom "X4v2"
private def contextFormula76 := Formula.implication contextFormula75 contextFormula1
private def contextFormula77 := Formula.atom "X4v1"
private def contextFormula78 := Formula.implication contextFormula77 contextFormula1
private def contextFormula79 := Formula.atom "ORX4"
private def contextFormula80 := Formula.implication contextFormula79 contextFormula1
private def contextFormula81 := Formula.implication contextFormula78 contextFormula80
private def contextFormula82 := Formula.implication contextFormula76 contextFormula81
private def contextFormula83 := Formula.implication contextFormula74 contextFormula82
private def contextFormula84 := Formula.implication contextFormula72 contextFormula83
private def contextFormula85 := Formula.implication contextFormula70 contextFormula84
private def contextFormula86 := Formula.implication contextFormula56 contextFormula70
private def contextFormula87 := Formula.implication contextFormula56 contextFormula72
private def contextFormula88 := Formula.implication contextFormula5 contextFormula74
private def contextFormula89 := Formula.implication contextFormula24 contextFormula76
private def contextFormula90 := Formula.implication contextFormula56 contextFormula78
private def contextFormula91 := Formula.implication contextFormula5 contextFormula27
private def contextFormula92 := Formula.implication contextFormula7 contextFormula19
private def contextFormula93 := Formula.implication contextFormula7 contextFormula21
private def contextFormula94 := Formula.implication contextFormula22 contextFormula49
private def contextFormula95 := Formula.implication contextFormula22 contextFormula51
private def contextFormula96 := Formula.implication contextFormula22 contextFormula53
private def contextFormula97 := Formula.implication contextFormula7 contextFormula55
private def contextFormula98 := Formula.implication contextFormula22 contextFormula57
private def contextFormula99 := Formula.implication contextFormula7 contextFormula25
private def contextFormula100 := Formula.implication contextFormula26 contextFormula49
private def contextFormula101 := Formula.implication contextFormula26 contextFormula51
private def contextFormula102 := Formula.implication contextFormula26 contextFormula53
private def contextFormula103 := Formula.implication contextFormula26 contextFormula57
private def contextFormula104 := Formula.implication contextFormula9 contextFormula19
private def contextFormula105 := Formula.implication contextFormula9 contextFormula21
private def contextFormula106 := Formula.implication contextFormula9 contextFormula23
private def contextFormula107 := Formula.implication contextFormula52 contextFormula70
private def contextFormula108 := Formula.implication contextFormula52 contextFormula72
private def contextFormula109 := Formula.implication contextFormula52 contextFormula74
private def contextFormula110 := Formula.implication contextFormula9 contextFormula78
private def contextFormula111 := Formula.implication contextFormula9 contextFormula57
private def contextFormula112 := Formula.implication contextFormula9 contextFormula27

def context : List Formula :=
  [contextFormula17, contextFormula34, contextFormula35, contextFormula36, contextFormula37, contextFormula38, contextFormula39, contextFormula28] ++
  [contextFormula40, contextFormula41, contextFormula42, contextFormula43, contextFormula44, contextFormula45, contextFormula46, contextFormula47] ++
  [contextFormula64, contextFormula65, contextFormula66, contextFormula67, contextFormula68, contextFormula85, contextFormula86, contextFormula87] ++
  [contextFormula88, contextFormula89, contextFormula90, contextFormula79, contextFormula58, contextFormula91, contextFormula92, contextFormula93] ++
  [contextFormula94, contextFormula95, contextFormula96, contextFormula97, contextFormula98, contextFormula99, contextFormula100, contextFormula101] ++
  [contextFormula102, contextFormula103, contextFormula104, contextFormula105, contextFormula106, contextFormula107, contextFormula108, contextFormula109] ++
  [contextFormula110, contextFormula111, contextFormula112, contextFormula11]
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
end DLDS.Instances.PathAndTwoIsolates
