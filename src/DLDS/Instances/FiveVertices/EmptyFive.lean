import DLDS.Instances.FiveVertices.Inputs
import DLDS.Compression.ContractionScan.Instances

namespace DLDS.Instances.EmptyFive
open DLDS.NonHamiltonicity DLDS.NonHamiltonicity.HamiltonianContext.Positional
open private no_cycle_of_registered_derivation from DLDS.Compression.ContractionScan.Instances

def sourceData : SourceGraphData := GraphProof.EmptyGraph.source 5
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
private def contextFormula48 := Formula.implication contextFormula5 contextFormula25
private def contextFormula49 := Formula.implication contextFormula5 contextFormula27
private def contextFormula50 := Formula.implication contextFormula7 contextFormula19
private def contextFormula51 := Formula.implication contextFormula7 contextFormula21
private def contextFormula52 := Formula.implication contextFormula7 contextFormula23
private def contextFormula53 := Formula.implication contextFormula7 contextFormula25
private def contextFormula54 := Formula.implication contextFormula7 contextFormula27
private def contextFormula55 := Formula.implication contextFormula9 contextFormula19
private def contextFormula56 := Formula.implication contextFormula9 contextFormula21
private def contextFormula57 := Formula.implication contextFormula9 contextFormula23
private def contextFormula58 := Formula.implication contextFormula9 contextFormula25
private def contextFormula59 := Formula.implication contextFormula9 contextFormula27

def context : List Formula := [contextFormula17, contextFormula34, contextFormula35, contextFormula36, contextFormula37, contextFormula38, contextFormula39, contextFormula28, contextFormula40, contextFormula41, contextFormula42, contextFormula43, contextFormula44, contextFormula45, contextFormula46, contextFormula47, contextFormula48, contextFormula49, contextFormula50, contextFormula51, contextFormula52, contextFormula53, contextFormula54, contextFormula55, contextFormula56, contextFormula57, contextFormula58, contextFormula59, contextFormula11]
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
  set_option maxRecDepth 16384 in decide_cbv
end DLDS.Instances.EmptyFive
