import DLDS.Compression.SharingFamily.Uniform.Cone
import DLDS.Compression.SharingFamily.Uniform.Region
import DLDS.Compression.SharingFamily.Uniform.Zero.Delivery
import DLDS.Flow.MixedDomain.Closure

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion
namespace DLDS.Compression.Ancestry.Uniform

/-- The part of the original fresh cone strictly above its immediate premises. -/
def deepCone (s : State) (v : Vertex) : List Vertex :=
  (properCone s v).filter fun x=>v.LEVEL+1<x.LEVEL

theorem deep_cone_member {s v x} (member : x∈deepCone s v) :
    x∈properCone s v ∧ v.LEVEL+1<x.LEVEL := by simpa [deepCone] using member

theorem deep_cone_input (s : State) (v : Vertex) (levels : _root_.DLDS.Flow.UnitLevels s.graph)
    (clean : DLDS.Compression.Fan.pureConeB s v=true) (x : Vertex) (inside : x∈properCone s v)
    (q : Production) (selected : Selected s.productionList s.graph x q) (input : Use Vertex)
    (member : input∈q.inputs) : input.port∈deepCone s v := by
  have facts := proper_cone_member inside
  have port := proper_cone_input s v levels clean x facts.1 (by omega) q selected input member
  have level := DLDS.Flow.selected_use_level levels selected input member
  apply List.mem_filter.mpr
  exact ⟨port,decide_eq_true (by omega)⟩

theorem transport_use_above (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) (input : Use Vertex)
    (same : u.LEVEL=v.LEVEL) (above : v.LEVEL < input.port.LEVEL) : transportUse u v p input=input := by
  have left : input.port≠u := by intro eq; rw [eq] at above; omega
  have right : input.port≠v := by intro eq; rw [eq] at above; omega
  cases input
  simp_all [transportUse,location_above]


theorem proper_cone_words_empty (s : State) (v : Vertex) (levels : _root_.DLDS.Flow.UnitLevels s.graph)
    (clean : DLDS.Compression.Fan.pureConeB s v=true) (fuel : Nat) (x : Vertex) (hx : x∈properCone s v)
    (r : _root_.DLDS.Flow.Routes.Route) (member : r∈DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel x) : r.2=[] := by
  apply DLDS.Compression.Fan.cone_words_empty s.productionList s.graph (properCone s v) _
    (seeds_empty_of_no_record s.graph s.productionList _ (proper_cone_no_record s v clean)) fuel x hx r
    (DLDS.Flow.SeedFirstProduction.evaluate_subset _ _ fuel x member)
  intro y hy q selected input hi
  exact proper_cone_input s v levels clean y (proper_cone_member hy).1
    (Nat.le_of_lt (proper_cone_member hy).2) q selected input hi

end DLDS.Compression.Ancestry.Uniform

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion
namespace DLDS.Compression.Ancestry.Uniform

theorem transport_variant_cross {chosen : Prop} (d : Graph) (u v x : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (colours : ∀e∈d.EDGES,(transportDeduction u v p e).COLOUR=e.COLOUR)
    (input : Use Vertex) (edge : input.edge id x∈d.EDGES) (prior updated : _root_.DLDS.Flow.Routes.Route) (tail : ColourPath)
    (variant : ZeroVariant chosen prior updated) (crossed : cross input prior=some tail) :
    cross (transportUse u v p input) updated=some tail := by
  have colour := colours _ edge
  change (transportUse u v p input).colour=input.colour at colour
  apply zero_variant_cross input _ colour ?_ prior updated tail variant crossed
  simp only [transportUse]
  split <;> simp_all

end DLDS.Compression.Ancestry.Uniform

end
