import DLDS.Compression.SharingFamily.Uniform.NonemptyPaths

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform


theorem deduction_selected (s : State) (u v x : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (q : Production)
    (selected : Selected s.productionList s.graph x q) :
    Selected (deduction s u v p).productionList (deduction s u v p).graph (location u v x)
      (transportProduction (deductionGraph s.graph u v p) u v p (x,q)) :=
  ⟨List.mem_map.mpr ⟨(x,q),selected.1,rfl⟩,deduction_guard s.graph u v x p matched q selected.2⟩


end DLDS.Compression.Ancestry.Uniform

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

theorem realized_endpoint_listed {k s} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (nonempty : NonemptyPaths s.graph)
    (a : Ancestral) (member : a∈s.graph.PATHS) : a.END∈s.graph.NODES := by
  cases word : a.COLOURS with
  | nil => exact False.elim (nonempty a member word)
  | cons c tail =>
    obtain ⟨e,he,source,_,_⟩ := DLDS.Compression.SharingFamily.WalkImages.walk_cons_view (frame.realized a member) word
    exact source ▸ (frame.incidence.attached e he).1

theorem location_number_without_right (u v x : Vertex) (right : x≠v) :
    (location u v x).NUMBER=x.NUMBER := by
  by_cases left : x=u <;> simp [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,DLDS.Compression.Contraction.replacement,left,right]

theorem location_injective_without_right (d : Graph) (u v x y : Vertex)
    (numbers : (d.NODES.map Vertex.NUMBER).Nodup) (hx : x∈d.NODES) (hy : y∈d.NODES)
    (xv : x≠v) (yv : y≠v) (eq : location u v x=location u v y) : x=y := by
  apply List.inj_on_of_nodup_map numbers hx hy
  have number := congrArg Vertex.NUMBER eq
  simpa only [location_number_without_right u v x xv,location_number_without_right u v y yv] using number

theorem side_derived_endpoint (d : Graph) (f : Vertex→Vertex) (change : Deduction→Deduction)
    (x : Vertex) (kind : DLDS.Compression.Contraction.Kind) (derived : kind≠.extended ∧ kind≠.hypothesis)
    (b : Ancestral) (member : b∈side d f change x kind) :
    ∃e∈_root_.DLDS.Compression.MixedEliminationContraction.incoming d x,b.END=f e.START := by
  simp only [side,beq_eq_false_iff_ne.mpr derived.1,beq_eq_false_iff_ne.mpr derived.2,
    Bool.false_eq_true,ite_false] at member
  split at member
  · obtain ⟨e,he,out,_,rfl⟩ := (by simpa only [List.mem_flatMap,List.mem_map] using member)
    exact ⟨e,he,rfl⟩
  · obtain ⟨a,_,e,he,w,_,rfl⟩ := (by simpa only [List.mem_flatMap,List.mem_map] using member)
    exact ⟨e,he,rfl⟩


end DLDS.Compression.Ancestry.Uniform

end
