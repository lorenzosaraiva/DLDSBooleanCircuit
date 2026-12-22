import DLDS.Compression.SharingFamily.MUEPhase.AncestralPeers
import DLDS.Compression.SharingFamily.MUEPhase.ContextTrace
import DLDS.Compression.SharingFamily.MUEPhase.Rule.Paths

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

theorem collapsed_node_image (nodes : List Vertex) (u v x : Vertex)
    (left : u∈nodes) (different : u≠v) (listed : x∈nodes) :
    location u v x∈(nodes.filter fun a=>a != v).map (location u v) := by
  by_cases right : x=v
  · refine List.mem_map.mpr ⟨u,List.mem_filter.mpr ⟨left,by simpa⟩,?_⟩
    simp [right,location_point]
  · exact List.mem_map.mpr ⟨x,List.mem_filter.mpr ⟨listed,by simpa⟩,rfl⟩

theorem ancestral_peer_map {d target : Graph} {u v : Vertex}
    (before : FreshAncestralPeers d) (same : u.LEVEL=v.LEVEL) (formula : u.FORMULA=v.FORMULA)
    (forward : ∀x∈d.NODES,location u v x∈target.NODES)
    (a : Ancestral) (member : a∈d.PATHS) (fresh : (location u v a.END).COLLAPSED=false) :
    ∃x∈target.NODES,x≠location u v a.END ∧ x.LEVEL=(location u v a.END).LEVEL ∧
      x.FORMULA=(location u v a.END).FORMULA := by
  have away : a.END≠u ∧ a.END≠v := by
    constructor <;> intro eq <;> simp [eq,location_point,DLDS.Compression.Contraction.replacement] at fresh
  have fixed : location u v a.END=a.END := by simp [location_point,away.1,away.2]
  obtain ⟨x,hx,different,level,form⟩ := before a member (by simpa only [fixed] using fresh)
  refine ⟨location u v x,forward x hx,?_,?_,?_⟩
  · intro eq
    by_cases selected : x=u ∨ x=v
    · have flag : (location u v x).COLLAPSED=true := by simp [location_point,selected,DLDS.Compression.Contraction.replacement]
      rw [eq,fresh] at flag; contradiction
    · exact different (by simpa [location_point,selected,away.1,away.2] using eq)
  · simpa only [DLDS.Compression.Fan.location_level u v same] using level
  · simpa only [location_formula u v formula] using form

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_deduction_ancestral_peers {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (before : FreshAncestralPeers s.graph)
    (p : DLDS.Compression.Contraction.Plan) (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) :
    FreshAncestralPeers (deduction s u v p).graph := by
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  have pair := pending_pair .mue s.graph u v member
  have frame := trace_frame trace (initial_frame k)
  have forward := fun x hx=>DLDS.Compression.ContractionAlgebra.endpoint_member s.graph u v x p pair.1 pair.2.2.1 hx
  intro b hb fresh
  rcases mue_deduction_record_preimage trace head p matched b hb with ⟨a,ha,_,rfl⟩|⟨x,hx,e,he,ending⟩
  · exact ancestral_peer_map before pair.2.2.2.1 pair.2.2.2.2 forward a ha fresh
  · have edge : e∈s.graph.EDGES ∧ e.END=x := by simpa [_root_.DLDS.Compression.MixedEliminationContraction.incoming] using he
    obtain ⟨f,hf,which,_,different,level,formula⟩ := mue_input_peer trace head e edge.1 (by simpa only [edge.2] using hx.1)
    have levE := frame.levels e edge.1
    have levF := frame.levels f hf
    have fixedE : location u v e.START=e.START := by
      apply location_above u v e.START pair.2.2.2.1
      rcases hx.1 with h|h <;> rw [edge.2,h] at levE <;> omega
    have fixedF : location u v f.START=f.START := by
      apply location_above u v f.START pair.2.2.2.1
      rcases which with h|h <;> rw [h] at levF <;> omega
    refine ⟨location u v f.START,forward f.START (frame.incidence.attached f hf).1,?_,?_,?_⟩
    · simpa only [ending,fixedE,fixedF] using different
    · simpa only [ending,fixedE,fixedF] using level
    · simpa only [ending,fixedE,fixedF] using formula

theorem mue_fan_ancestral_peers {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (before : FreshAncestralPeers s.graph)
    (p : DLDS.Compression.Fan.Plan) (matched : DLDS.Compression.Fan.plan s u v=.ok p) :
    FreshAncestralPeers (DLDS.Compression.Fan.applyPlan s u v p).graph := by
  have pair := pending_pair .mue s.graph u v (by rw [head]; simp)
  have nodes : (DLDS.Compression.Fan.applyPlan s u v p).graph.NODES=
      (s.graph.NODES.filter fun x=>x != v).map (location u v) := by
    apply List.map_congr_left
    intro x hx
    have xv : x≠v := by simpa using (List.mem_filter.mp hx).2
    simp [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,xv]
  have forward : ∀x∈s.graph.NODES,location u v x∈(DLDS.Compression.Fan.applyPlan s u v p).graph.NODES := by
    intro x hx; rw [nodes]; exact collapsed_node_image _ _ _ _ pair.1 pair.2.2.1 hx
  intro b hb fresh
  simp only [DLDS.Compression.Fan.applyPlan,DLDS.Compression.Fan.graph,List.mem_eraseDups,List.mem_map,DLDS.Compression.Fan.records,List.mem_append] at hb
  obtain ⟨a,(kept|moved)|updated,rfl⟩ := hb
  · exact ancestral_peer_map before pair.2.2.2.1 pair.2.2.2.2 forward a (List.mem_filter.mp kept).1 fresh
  · obtain ⟨prior,_,rfl⟩ := moved
    simp [DLDS.Compression.Contraction.mapAncestor,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,DLDS.Compression.Contraction.replacement] at fresh
  · cases List.mem_singleton.mp updated
    simp [DLDS.Compression.Contraction.mapAncestor,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,DLDS.Compression.Contraction.replacement] at fresh

theorem recolour_ancestral_peers (s : State) (selected : Deduction)
    (before : FreshAncestralPeers s.graph) : FreshAncestralPeers (DLDS.Compression.JointRecolour.apply s selected).graph := by
  intro a ha fresh
  obtain ⟨prior,ho,ha⟩ := List.mem_flatMap.mp (List.mem_eraseDups.mp ha)
  obtain ⟨w,_,rfl⟩ := List.mem_map.mp ha
  exact before prior ho fresh

theorem mue_joint_ancestral_peers {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (before : FreshAncestralPeers s.graph)
    (z : State) (chosen : joint s u v=some z) : FreshAncestralPeers z.graph := by
  simp only [joint,Bind.bind,Option.bind] at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error message => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption] at chosen
    repeat' first | contradiction | split at chosen | dsimp at chosen
    all_goals cases chosen; exact recolour_ancestral_peers _ _ (mue_fan_ancestral_peers trace head before p hp)

theorem mue_next_ancestral_peers {k s u v rest name z} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (before : FreshAncestralPeers s.graph)
    (chosen : next .mue s u v=some (name,z)) : FreshAncestralPeers z.graph := by
  simp only [next] at chosen
  split at chosen
  · rename_i p hp
    split at chosen
    · cases chosen; exact mue_deduction_ancestral_peers trace head before p hp
    · contradiction
  · cases h : joint s u v with
    | none => simp [h] at chosen
    | some out =>
      simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
      rcases chosen with ⟨rfl,rfl⟩
      exact mue_joint_ancestral_peers trace head before out h

theorem mue_action_ancestral_peers {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (before : FreshAncestralPeers s.graph)
    (a : DLDS.Compression.Adaptive.Action s) (chosen : action .mue s u v=some a) : FreshAncestralPeers a.next.graph := by
  unfold action at chosen
  cases h : next .mue s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact mue_next_ancestral_peers trace head before h
    · contradiction

theorem Trace.transitive {phase s z out} (first : Trace phase s z) (last : Trace phase z out) : Trace phase s out := by
  induction first with
  | refl => exact last
  | step head chosen _ ih => exact .step head chosen (ih last)

theorem mue_trace_ancestral_peers {k s z} (trace : Trace .mue s z)
    (past : Trace .mue (initial k) s) (before : FreshAncestralPeers s.graph) : FreshAncestralPeers z.graph := by
  induction trace with
  | refl => exact before
  | @step s z u v rest a head chosen tail ih =>
    exact ih (past.transitive (.step head chosen (.refl _))) (mue_action_ancestral_peers past head before a chosen)

theorem mue_ancestral_peers {k s} (trace : Trace .mue (initial k) s) : FreshAncestralPeers s.graph :=
  mue_trace_ancestral_peers trace (.refl _) (initial_ancestral_peers k)

/-- A fresh derived node below the current selection has no ancestral
records: such a record would retain another live member of its class. -/
theorem mue_below_fresh_arrivals {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (x : Vertex) (listed : x∈s.graph.NODES)
    (fresh : x.COLLAPSED=false) (derived : x.HYPOTHESIS=false) (below : x.LEVEL<u.LEVEL) :
    _root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph x=[] := by
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro a ha
  have member := (List.mem_filter.mp ha).1
  have ending : a.END=x := by simpa using (List.mem_filter.mp ha).2
  obtain ⟨y,hy,ne,level,formula⟩ := mue_ancestral_peers trace a member (by simpa only [ending] using fresh)
  rw [ending] at ne level formula
  have notPure : pureHyp s.graph x=false := by simp [pureHyp,derived]
  have pendingPair {a b : Vertex} (raw : (a,b)∈DLDS.Compression.Adaptive.pairs s.graph.NODES)
      (hasX : a=x ∨ b=x) : (a,b)∈pending .mue s.graph := by
    apply List.mem_mergeSort.mpr
    apply List.mem_filter.mpr
    refine ⟨raw,?_⟩
    rcases hasX with rfl|rfl <;> simp [notPure]
  rcases DLDS.Compression.Adaptive.collision_pair s.graph.NODES y x hy listed ne level formula with first|second
  · have bound := DLDS.Compression.SharingFamily.Prefix.first_least .mue s.graph (u,v) rest head (y,x) (pendingPair first (Or.inr rfl))
    change u.LEVEL≤y.LEVEL at bound
    omega
  · have bound := DLDS.Compression.SharingFamily.Prefix.first_least .mue s.graph (u,v) rest head (x,y) (pendingPair second (Or.inl rfl))
    change u.LEVEL≤x.LEVEL at bound
    omega

end DLDS.Compression.Ancestry.AncestrySchedule

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_left_empty_consumer_fresh {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (fresh : u.COLLAPSED=false)
    (empty : _root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph u=[]) (e : Deduction)
    (member : e∈s.graph.EDGES) (source : e.START=u) : e.END.COLLAPSED=false := by
  cases flag : e.END.COLLAPSED with
  | false => rfl
  | true =>
    have frame := trace_frame trace (initial_frame k)
    have pair := pending_pair .mue s.graph u v (by rw [head]; simp)
    rcases mue_fresh_context trace u pair.1 fresh e member source flag with record|earlier
    · obtain ⟨a,ha,ending⟩ := record
      have found : a∈_root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph u := List.mem_filter.mpr ⟨ha,by simpa using ending⟩
      simpa [empty] using found
    · obtain ⟨w,g,hw,_,_,_⟩ := earlier
      exact False.elim (pending_left_first s.graph .mue (List.Nodup.of_map Vertex.NUMBER frame.numbers) u v rest head w hw)


end DLDS.Compression.Ancestry.AncestrySchedule

end
