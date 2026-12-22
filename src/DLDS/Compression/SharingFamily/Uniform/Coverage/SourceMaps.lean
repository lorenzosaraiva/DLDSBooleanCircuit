import DLDS.Compression.SharingFamily.Uniform.Coverage.Sources

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow.AuthorizedColourWalk
namespace DLDS.Compression.Ancestry.Uniform

theorem filtered_preimage (nodes : List Vertex) (u v fresh : Vertex) (f : Vertex → Vertex)
    (point : ∀x,f x=if x=u ∨ x=v then fresh else x) (x : Vertex)
    (member : x∈(nodes.filter fun a=>a != v).map (fun a=>if a==u then fresh else a)) :
    ∃ prior∈nodes,f prior=x := by
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp member
  have priorNe : prior≠v := by simpa using (List.mem_filter.mp ho).2
  exact ⟨prior,(List.mem_filter.mp ho).1,by simp [point,priorNe]⟩

theorem location_point (u v x : Vertex) :
    location u v x=if x=u ∨ x=v then DLDS.Compression.Contraction.replacement u v else x := by
  simp [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint]


theorem deduction_collapse (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) :
    CollapseMap s.graph (deduction s u v p).graph u v (DLDS.Compression.Contraction.replacement u v)
      (location u v) (transportDeduction u v p) := by
  have same := (DLDS.Flow.Fusion.matched_pair _ _ _ _ matched).2.2.2
  refine { toEdgeMap:=deduction_mapping s.graph u v p matched
           point:=location_point u v
           nodes:=?_
           edges:=?_
           hyp:=_root_.DLDS.Flow.Fusion.mapped_hypothesis u v
           formula:=location_formula u v same
           collapsed:=rfl
           ordinary:=?_ }
  · intro x hx
    exact filtered_preimage s.graph.NODES u v _ _ (location_point u v) x hx
  · exact DLDS.Compression.SharingFamily.Preservation.edge_preimage s.graph u v p matched
  · intro e different
    have left : e.START≠u := by intro eq; simpa [eq,location_point] using different
    have right : e.START≠v := by intro eq; simpa [eq,location_point] using different
    simp [transportDeduction,transportUse,left,right]

theorem fan_collapse (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (different : u≠v) (same : u.FORMULA=v.FORMULA) (matched : DLDS.Compression.Fan.plan s u v=.ok p) :
    CollapseMap s.graph (DLDS.Compression.Fan.applyPlan s u v p).graph u v (DLDS.Compression.Contraction.replacement u v)
      (location u v) (DLDS.Compression.SharingFamily.Preservation.fanEdge u v p) := by
  have presentation := DLDS.Compression.Fan.plan_presentation s u v p matched
  have source : p.freshUse.START=v := by
    have member : p.freshUse∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph v := by rw [presentation.fresh]; simp
    exact ((DLDS.Compression.Fan.outgoing_member _ _ _).mp member).2
  refine { toEdgeMap:=fan_mapping s u v p presentation
           point:=location_point u v
           nodes:=?_
           edges:=DLDS.Compression.SharingFamily.Preservation.fan_preimage s u v p different presentation
           hyp:=_root_.DLDS.Flow.Fusion.mapped_hypothesis u v
           formula:=location_formula u v same
           collapsed:=rfl
           ordinary:=?_ }
  · intro x hx
    exact filtered_preimage s.graph.NODES u v _ _ (location_point u v) x hx
  · intro e different
    have ne : e≠p.freshUse := by intro eq; simpa [eq,source,location_point] using different
    simp [DLDS.Compression.SharingFamily.Preservation.fanEdge,ne,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction]

theorem CollapseMap.recolour {d target u v fresh f change} (m : CollapseMap d target u v fresh f change)
    (selected : Deduction) (source : selected.START=fresh) :
    CollapseMap d (DLDS.Compression.JointRecolour.graph target selected) u v fresh f
      (fun e=>DLDS.Compression.JointRecolour.edgeMap selected (change e)) := by
  refine { member:=?_
           start:=?_
           finish:=?_
           point:=m.point
           nodes:=m.nodes
           edges:=?_
           hyp:=m.hyp
           formula:=m.formula
           collapsed:=m.collapsed
           ordinary:=?_ }
  · intro e he
    simp only [DLDS.Compression.JointRecolour.graph,List.mem_eraseDups,List.mem_map]
    exact ⟨change e,m.member e he,rfl⟩
  · intro e; simpa using m.start e
  · intro e; simpa using m.finish e
  · intro e he
    obtain ⟨middle,hm,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp he)
    obtain ⟨prior,ho,rfl⟩ := m.edges middle hm
    exact ⟨prior,ho,rfl⟩
  · intro e different
    have ne : change e≠selected := by
      intro eq
      exact different ((m.start e).symm.trans ((congrArg Deduction.START eq).trans source))
    simpa [DLDS.Compression.JointRecolour.edgeMap,ne] using m.ordinary e different

theorem joint_collapse (s : State) (u v : Vertex) (z : State)
    (different : u≠v) (same : u.FORMULA=v.FORMULA) (chosen : joint s u v=some z) :
    ∃ change,CollapseMap s.graph z.graph u v (DLDS.Compression.Contraction.replacement u v) (location u v) change := by
  simp only [joint,Bind.bind,Option.bind] at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error message => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption] at chosen
    cases commonEq : p.common with
    | nil => simp [commonEq] at chosen
    | cons common rest =>
      simp only [commonEq] at chosen
      have presentation := DLDS.Compression.Fan.plan_presentation s u v p hp
      have commonMember : common∈p.common := by rw [commonEq]; simp
      have source : common.START=u := by
        have prior : common∈p.priorUses := (List.mem_filter.mp (presentation.groups ▸ commonMember)).1
        rw [presentation.prior] at prior
        exact ((DLDS.Compression.Fan.outgoing_member _ _ _).mp prior).2
      have mapped : (_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common).START=
          DLDS.Compression.Contraction.replacement u v := by simp [_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,source]
      repeat' first | contradiction | split at chosen | dsimp at chosen
      all_goals
        cases chosen
        exact ⟨_,(fan_collapse s u v p different same hp).recolour _ mapped⟩

theorem mde_collapse (s : State) (u v : Vertex) (l r : Deduction) (same : u.FORMULA=v.FORMULA) :
    CollapseMap s.graph (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)).graph u v (DLDS.Compression.MixedEliminationContraction.replacement u v)
      (mdeLoc u v) (DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.MixedEliminationContraction.replacement u v)) := by
  have point : ∀x,mdeLoc u v x=if x=u ∨ x=v then DLDS.Compression.MixedEliminationContraction.replacement u v else x := by
    intro x; simp [mdeLoc,DLDS.Compression.MixedEliminationContraction.replaceEndpoint]
  refine { toEdgeMap:=mde_mapping s u v l r
           point:=point
           nodes:=?_
           edges:=?_
           hyp:=mde_hypothesis u v
           formula:=mde_formula u v same
           collapsed:=rfl
           ordinary:=fun _ _=>⟨rfl,rfl⟩ }
  · intro x hx
    exact filtered_preimage s.graph.NODES u v _ _ point x hx
  · intro e he
    exact List.mem_map.mp (List.mem_eraseDups.mp he)

end DLDS.Compression.Ancestry.Uniform
