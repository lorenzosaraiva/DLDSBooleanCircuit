import DLDS.Compression.SharingFamily.MUEPhase.Derived.Cone
import DLDS.Compression.SharingFamily.MUEPhase.Rule.Paths

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open DLDS.Compression.SharingDependencyCoherence DLDS.Flow.AuthorizedDependencyCoherence
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_selected_cone_live {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (y : Vertex) (fresh : FreshSide u v y) :
    ∀fuel x,x∈properCone s y → countAbove s.graph x<fuel →
      (Γ k x,[])∈DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel x := by
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  have frame := trace_frame trace (initial_frame k)
  have pair := pending_pair .mue s.graph u v member
  have clean := mue_selected_fresh_cone trace head y fresh
  have hy : y∈s.graph.NODES := fresh.1.elim (fun h=>h ▸ pair.1) (fun h=>h ▸ pair.2.1)
  have level : y.LEVEL=u.LEVEL := by rcases fresh.1 with rfl|rfl <;> omega
  have covered := mue_trace_covered trace (initial_covered k).1 (initial_covered k).2
  have seeds := trace_addresses trace (initial_addresses k)
  have labels := mue_trace_labels trace (initial_labels k)
  have ports := mue_trace_ports trace (initial_ports k)
  have listed (x : Vertex) (hx : x∈properCone s y) : x∈s.graph.NODES :=
    chain_listed frame.incidence.attached hy (cone_chain _ _ _ _ (proper_cone_member hx).1)
  have closed (x : Vertex) (hx : x∈properCone s y) (q : Production) (selected : Selected s.productionList s.graph x q)
      (input : Use Vertex) (hi : input∈q.inputs) : input.port∈properCone s y :=
    proper_cone_input s y frame.levels clean x (proper_cone_member hx).1 (Nat.le_of_lt (proper_cone_member hx).2) q selected input hi
  apply plain_region_live frame covered.1 covered.2 seeds labels (properCone s y) listed closed
  · intro x hx q selected input hi
    have inside := closed x hx q selected input hi
    have freshPort := mue_above_fresh trace u v member input.port (listed _ inside)
      (by have above:=(proper_cone_member inside).2; omega)
    exact ((ports input.port (listed _ inside) freshPort).1 _ (selected_edge selected input hi) rfl).1
  · exact fun x hx a ha=>proper_cone_no_record s y clean x hx a ha

theorem mue_deduction_deep_selected {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (y : Vertex) (fresh : FreshSide u v y)
    (x : Vertex) (hx : x∈deepCone s y) (q : Production) (selected : Selected s.productionList s.graph x q) :
    Selected (deduction s u v p).productionList (deduction s u v p).graph x (plainRule q) := by
  have frame := trace_frame trace (initial_frame k)
  have same := (DLDS.Flow.Fusion.matched_boundary s.graph u v p matched).sameLevel
  have level : y.LEVEL=v.LEVEL := by rcases fresh.1 with rfl|rfl <;> omega
  have clean := mue_selected_fresh_cone trace head y fresh
  have facts := deep_cone_member hx
  have fixed := location_above u v x same (by omega)
  have empty := addresses_nil_of_no_record _ x (mue_deduction_deep_no_record trace head p matched y fresh x facts.1 facts.2)
  have inputs (input : Use Vertex) (hi : input∈q.inputs) : transportUse u v p input=input := by
    have inside := deep_cone_input s y frame.levels clean x facts.1 q selected input hi
    exact transport_use_above u v p input same (by have h:=(deep_cone_member inside).2; omega)
  have moved := deduction_selected s u v x p matched q selected
  rw [fixed] at moved
  cases q with
  | hyp ss => simpa only [transportProduction,fixed,empty,plainRule] using moved
  | intro a input ss =>
    simpa only [transportProduction,fixed,empty,plainRule,inputs input (by simp [Rule.inputs])] using moved
  | elim m n ss =>
    simpa only [transportProduction,fixed,empty,plainRule,inputs m (by simp [Rule.inputs]),
      inputs n (by simp [Rule.inputs])] using moved

theorem mue_deduction_deep_routes {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (y : Vertex) (fresh : FreshSide u v y) :
    ∀fuel x,x∈deepCone s y → DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel x ⊆
      DLDS.Flow.SeedFirstProduction.evaluate (deduction s u v p).productionList (deduction s u v p).graph fuel x := by
  have frame := trace_frame trace (initial_frame k)
  have clean := mue_selected_fresh_cone trace head y fresh
  apply region_transport s (deduction s u v p) (deepCone s y)
  · intro x hx q selected input hi
    exact deep_cone_input s y frame.levels clean x (deep_cone_member hx).1 q selected input hi
  · apply seeds_empty_of_no_record
    intro x hx a ha
    exact proper_cone_no_record s y clean x (deep_cone_member hx).1 a ha
  · exact mue_deduction_deep_selected trace head p matched y fresh

end DLDS.Compression.Ancestry.AncestrySchedule
