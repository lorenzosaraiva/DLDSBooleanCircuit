import DLDS.Compression.SharingFamily.MUEPhase.OrderedInputs

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

theorem fan_left_collapsed (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) : u.COLLAPSED=true := by
  by_cases flag : u.COLLAPSED=true
  · exact flag
  · have no := Bool.eq_false_iff.mpr flag
    simp only [DLDS.Compression.Fan.plan,no,Bool.and_false,Bool.false_and,Bool.not_false,ite_true] at matched
    contradiction

theorem fan_retained_endpoint (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (a : Ancestral) (member : a∈s.graph.PATHS) (av : a.END≠v) :
    ∃ b∈(DLDS.Compression.Fan.applyPlan s u v p).graph.PATHS,b.END=location u v a.END := by
  refine ⟨DLDS.Compression.Contraction.mapAncestor u v (DLDS.Compression.Contraction.replacement u v) a,?_,rfl⟩
  simp only [DLDS.Compression.Fan.applyPlan,DLDS.Compression.Fan.graph,List.mem_eraseDups,List.mem_map]
  refine ⟨a,?_,rfl⟩
  simp [DLDS.Compression.Fan.records,member,av]

theorem fan_input_earlier {k} (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (ordered : OrderedInputs s.graph)
    (pair : (u,v)∈DLDS.Compression.Adaptive.pairs s.graph.NODES) (e : Deduction)
    (member : e∈s.graph.EDGES) (target : e.END=v) (matched : DLDS.Compression.Fan.plan s u v=.ok p) :
    ∃w f,(w,location u v e.START)∈DLDS.Compression.Adaptive.pairs (DLDS.Compression.Fan.applyPlan s u v p).graph.NODES ∧
      f∈(DLDS.Compression.Fan.applyPlan s u v p).graph.EDGES ∧ f.START=w ∧ f.END=location u v e.END := by
  have facts := DLDS.Compression.Adaptive.pair_sound _ u v pair
  obtain ⟨g,hg,ending,earlier⟩ := ordered u v pair e member target
  have gLevel := frame.levels g hg
  have eLevel := frame.levels e member
  rw [ending] at gLevel
  rw [target] at eLevel
  have gu : g.START≠u := by intro eq; rw [eq] at gLevel; omega
  have gv : g.START≠v := by intro eq; rw [eq] at gLevel; omega
  have eu : e.START≠u := by intro eq; rw [eq] at eLevel; omega
  have ev : e.START≠v := by intro eq; rw [eq] at eLevel; omega
  have fg : location u v g.START=g.START := by simp [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,gu,gv]
  have fe : location u v e.START=e.START := by simp [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,eu,ev]
  have nodes : (DLDS.Compression.Fan.applyPlan s u v p).graph.NODES=
      (s.graph.NODES.filter fun x=>x != v).map (location u v) := by
    apply List.map_congr_left
    intro x hx
    have xv : x≠v := by simpa using (List.mem_filter.mp hx).2
    simp [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,xv]
  have mapping := fan_mapping s u v p (DLDS.Compression.Fan.plan_presentation s u v p matched)
  refine ⟨location u v g.START,DLDS.Compression.SharingFamily.Preservation.fanEdge u v p g,?_,mapping.member g hg,mapping.start g,?_⟩
  · rw [nodes]
    exact pair_map_kept (location u v)
      (pair_filter_kept (fun x=>x != v) earlier (by simpa) (by simpa))
      (by simpa only [fg,fe] using (DLDS.Compression.Adaptive.pair_sound _ _ _ earlier).2.2.1)
      (DLDS.Compression.Fan.location_level u v facts.2.2.2.1) (location_formula u v facts.2.2.2.2)
  · rw [mapping.finish,ending,target]
    simp [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint]

theorem joint_context_data {k} (s : State) (u v : Vertex) (z : State)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (ordered : OrderedInputs s.graph)
    (pair : (u,v)∈DLDS.Compression.Adaptive.pairs s.graph.NODES) (chosen : joint s u v=some z) :
    (∀a∈s.graph.PATHS,a.END≠u → a.END≠v →
      ∃b∈z.graph.PATHS,b.END=location u v a.END) ∧
    (∀e∈s.graph.EDGES,(e.END=u ∨ e.END=v) → e.END.COLLAPSED=false →
      (∃a∈z.graph.PATHS,a.END=location u v e.START) ∨
        ∃w g,(w,location u v e.START)∈DLDS.Compression.Adaptive.pairs z.graph.NODES ∧
          g∈z.graph.EDGES ∧ g.START=w ∧ g.END=location u v e.END) := by
  unfold joint at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error message => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption,Bind.bind,Option.bind] at chosen
    cases hc : p.common with
    | nil => simp [hc] at chosen
    | cons common rest =>
      simp only [hc] at chosen
      split at chosen
      · contradiction
      · split at chosen
        · rename_i supported
          cases chosen
          constructor
          · intro a ha _ av
            obtain ⟨b,hb,ending⟩ := fan_retained_endpoint s u v p a ha av
            obtain ⟨word,hw,_⟩ := DLDS.Compression.JointRecolour.supported_preserves_record _ _ supported b hb
            exact ⟨path b.START b.END word,hw,ending⟩
          · intro e he target fresh
            have ev : e.END=v := by
              rcases target with left|right
              · rw [left,fan_left_collapsed s u v p hp] at fresh; contradiction
              · exact right
            obtain ⟨w,g,pairG,hg,gs,ge⟩ := fan_input_earlier s u v p frame ordered pair e he ev hp
            refine Or.inr ⟨w,DLDS.Compression.JointRecolour.edgeMap
              (_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common) g,pairG,?_,?_,?_⟩
            · exact List.mem_eraseDups.mpr (List.mem_map.mpr ⟨g,hg,rfl⟩)
            · simpa only [DLDS.Compression.JointRecolour.edgeMap_start] using gs
            · simpa only [DLDS.Compression.JointRecolour.edgeMap_end] using ge
        · contradiction

end DLDS.Compression.Ancestry.Uniform
