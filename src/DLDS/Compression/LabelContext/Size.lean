import DLDS.Compression.DistinctUses.Size
import DLDS.Compression.LabelContext.Edges
import DLDS.Flow.ColouredGraphSize.Counts


section
open DLDS.Flow.Semantic DLDS.Compression.Fusion DLDS.Size.GraphSymbolSize DLDS.Size.ColourClasses DLDS.Size.ColouredGraphSize DLDS.Flow.GridCertificateSoundness
namespace DLDS.Size.LabelContext

def sizePolynomial (N H width multiplicity : Nat) : Nat :=
  let b := (H+1)*N
  b + b*N*(width+1)*(N+4) + b^2*multiplicity*(H+2)


theorem supported_rewritten_size (t : DLDS.NaturalDeduction.Tree) (multiplicity : Nat)
    (g : Graph) (labelBound : ∀ v, (labelsAt g v).card ≤ _root_.DLDS.Size.contextWidth t + 1)
    (formulas : m g ≤ formulaCount t)
    (nodes : g.NODES.length ≤ (t.height+1)*formulaCount t)
    (sources : ∀ e ∈ g.EDGES, e.START ∈ g.NODES)
    (targets : ∀ v ∈ g.NODES, (targetsAt g v).card ≤ formulaCount t)
    (anc : ∀ a ∈ (_root_.DLDS.Size.rewriteColours g).PATHS, a.START ∈ (_root_.DLDS.Size.rewriteColours g).NODES ∧ a.END ∈ (_root_.DLDS.Size.rewriteColours g).NODES)
    (words : wmax (_root_.DLDS.Size.rewriteColours g) ≤ t.height)
    (mult : PathMultiplicity (_root_.DLDS.Size.rewriteColours g) multiplicity) :
    _root_.DLDS.Size.graphSize (_root_.DLDS.Size.rewriteColours g) ≤ sizePolynomial (formulaCount t) t.height (_root_.DLDS.Size.contextWidth t) multiplicity := by
  let d := _root_.DLDS.Size.rewriteColours g
  let b := (t.height+1)*formulaCount t
  have nd : d.NODES.length ≤ b := nodes
  have ed := rewritten_edges_total t g labelBound sources targets
  have ac := ancestors_bound d multiplicity (DLDS.Flow.Semantic.List.eraseDups_nodup' _) mult anc
  have mc : m d ≤ formulaCount t := formulas
  have ec : 3 + max 1 (m d) ≤ formulaCount t + 4 := by omega
  have ew : 2 + wmax d ≤ t.height + 2 := by dsimp [d]; omega
  calc
    _root_.DLDS.Size.graphSize d ≤ _ := deductionSize_bound_total d
    _ ≤ b + (b*formulaCount t*(_root_.DLDS.Size.contextWidth t+1))*(formulaCount t+4) +
        (b^2*multiplicity)*(t.height+2) := by
      apply Nat.add_le_add
      · apply Nat.add_le_add nd
        apply Nat.mul_le_mul _ ec
        exact ed.trans (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ nd))
      · exact Nat.mul_le_mul (ac.trans (Nat.mul_le_mul_right _ (Nat.pow_le_pow_left nd 2))) ew
    _ = _ := rfl


end DLDS.Size.LabelContext

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Size.ColourClasses DLDS.Flow.GridCertificateSoundness DLDS.Flow.ProductionFlow DLDS.Compression.HorizontalCompressionInput DLDS.Size.CrossCertificate
namespace DLDS.Size.LabelContext


end DLDS.Size.LabelContext

end
