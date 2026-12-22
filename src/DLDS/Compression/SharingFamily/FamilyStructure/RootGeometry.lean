import DLDS.Compression.Driver.ScheduleLevels
import DLDS.Compression.SharingFamily.FamilyStructure.Prefixes

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Flow
namespace DLDS.Compression.SharingFamily.Prefix

def RootShape (root : Vertex) (d : Graph) : Prop :=
  root∈d.NODES ∧ (∀ x∈d.NODES, x.LEVEL=0 → x=root) ∧
    ∀ x∈d.NODES, 0<x.LEVEL → ∃ e∈d.EDGES,e.START=x

theorem node_transfer (root u v fresh : Vertex) (d e : Graph)
    (prior : RootShape root d) (zero : root.LEVEL=0) (positive : 0<u.LEVEL)
    (same : u.LEVEL=v.LEVEL) (freshLevel : fresh.LEVEL=u.LEVEL)
    (nodes : e.NODES=(d.NODES.filter fun x=>x != v).map fun x=>if x==u then fresh else x)
    (updatedOut : ∃ f∈e.EDGES,f.START=fresh)
    (kept : ∀ f∈d.EDGES,f.START≠u → f.START≠v → ∃ g∈e.EDGES,g.START=f.START) :
    RootShape root e := by
  have ru : root≠u := by intro eq; rw [eq] at zero; omega
  have rv : root≠v := by intro eq; rw [eq] at zero; omega
  refine ⟨?_,?_,?_⟩
  · rw [nodes]
    apply List.mem_map.mpr
    exact ⟨root,List.mem_filter.mpr ⟨prior.1,by simpa using rv⟩,by simp [ru]⟩
  · intro x hx zx
    rw [nodes] at hx
    obtain ⟨y,hy,rfl⟩ := List.mem_map.mp hx
    by_cases yu : y=u
    · simp only [yu,beq_self_eq_true,ite_true] at zx; omega
    · simp only [beq_eq_false_iff_ne.mpr yu,Bool.false_eq_true,ite_false] at zx ⊢
      exact prior.2.1 y (List.mem_filter.mp hy).1 zx
  · intro x hx px
    rw [nodes] at hx
    obtain ⟨y,hy,rfl⟩ := List.mem_map.mp hx
    by_cases yu : y=u
    · simpa only [yu,beq_self_eq_true,ite_true] using updatedOut
    · simp only [beq_eq_false_iff_ne.mpr yu,Bool.false_eq_true,ite_false] at px ⊢
      obtain ⟨f,hf,fy⟩ := prior.2.2 y (List.mem_filter.mp hy).1 px
      simpa only [fy] using kept f hf (by simpa [fy] using yu) (by simpa [fy] using (List.mem_filter.mp hy).2)

theorem deduction_fresh_fixed (u v : Vertex) :
    location u v (DLDS.Compression.Contraction.replacement u v)=DLDS.Compression.Contraction.replacement u v := by
  unfold location _root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint
  split <;> rfl

theorem deduction_out (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) :
    ∃ e∈(DLDS.Compression.Contraction.rewrite d u v p).EDGES,e.START=DLDS.Compression.Contraction.replacement u v := by
  let fresh := DLDS.Compression.Contraction.replacement u v
  by_cases h : p.edgeCase=true
  · refine ⟨_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v fresh (edge fresh (p.leftOutgoing.headD p.rightOutgoing).END 0 []),?_,deduction_fresh_fixed u v⟩
    simp only [DLDS.Compression.Contraction.rewrite,h,ite_true,List.mem_eraseDups,List.mem_map,List.mem_append]
    exact ⟨_,Or.inr (by simp [fresh]),rfl⟩
  · refine ⟨_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v fresh (edge fresh p.rightOutgoing.END p.rightColour p.rightOutgoing.DEPENDENCY),?_,deduction_fresh_fixed u v⟩
    simp only [DLDS.Compression.Contraction.rewrite,h,ite_false,List.mem_eraseDups,List.mem_map,List.mem_append]
    exact ⟨edge fresh p.rightOutgoing.END p.rightColour p.rightOutgoing.DEPENDENCY,
      Or.inr (List.mem_append_right _ (List.mem_cons_self ..)),rfl⟩

theorem deduction_shape (root : Vertex) (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (prior : RootShape root d) (zero : root.LEVEL=0) (positive : 0<u.LEVEL) (same : u.LEVEL=v.LEVEL) :
    RootShape root (DLDS.Compression.Contraction.rewrite d u v p) := by
  apply node_transfer root u v (DLDS.Compression.Contraction.replacement u v) d _ prior zero positive same rfl rfl (deduction_out d u v p)
  intro e he eu ev
  refine ⟨_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) e,?_,?_⟩
  · simp only [DLDS.Compression.Contraction.rewrite,List.mem_eraseDups,List.mem_map,List.mem_append]
    exact ⟨e,Or.inl (List.mem_filter.mpr ⟨he,by simp [eu,ev]⟩),rfl⟩
  · simp [_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,eu,ev]

theorem fan_shape (root : Vertex) (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (prior : RootShape root s.graph) (zero : root.LEVEL=0) (same : u.LEVEL=v.LEVEL)
    (listed : u∈s.graph.NODES) (matched : DLDS.Compression.Fan.plan s u v=.ok p) :
    RootShape root (DLDS.Compression.Fan.applyPlan s u v p).graph := by
  have bd := fan_boundary s u v p matched
  obtain ⟨out,ho,hs⟩ := prior.2.2 u listed bd.1
  have member : out∈p.priorUses := by rw [bd.2.1]; exact List.mem_filter.mpr ⟨ho,by simpa using hs⟩
  apply node_transfer root u v (DLDS.Compression.Contraction.replacement u v) s.graph _ prior zero bd.1 same rfl rfl
  · refine ⟨_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) out,?_,?_⟩
    · simp only [DLDS.Compression.Fan.applyPlan,DLDS.Compression.Fan.graph,DLDS.Compression.Fan.outgoing,List.mem_eraseDups,List.mem_map,List.mem_append]
      exact ⟨out,Or.inr (Or.inl member),rfl⟩
    · simp [_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,hs]
  · intro e he eu ev
    refine ⟨_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) e,?_,?_⟩
    · simp only [DLDS.Compression.Fan.applyPlan,DLDS.Compression.Fan.graph,List.mem_eraseDups,List.mem_map,List.mem_append]
      exact ⟨e,Or.inl (List.mem_filter.mpr ⟨he,by simp [eu,ev]⟩),rfl⟩
    · simp [_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,eu,ev]

theorem recolour_shape (root : Vertex) (s : State) (e : Deduction) (prior : RootShape root s.graph) :
    RootShape root (DLDS.Compression.JointRecolour.apply s e).graph := by
  refine ⟨prior.1,prior.2.1,?_⟩
  intro x hx positive
  obtain ⟨f,hf,fx⟩ := prior.2.2 x hx positive
  refine ⟨DLDS.Compression.JointRecolour.edgeMap e f,?_,?_⟩
  · simp only [DLDS.Compression.JointRecolour.apply,DLDS.Compression.JointRecolour.graph,List.mem_eraseDups,List.mem_map]
    exact ⟨f,hf,rfl⟩
  · simpa using fx

theorem mde_shape (root : Vertex) (s : State) (u v : Vertex) (left right : Deduction)
    (prior : RootShape root s.graph) (zero : root.LEVEL=0) (positive : 0<u.LEVEL)
    (same : u.LEVEL=v.LEVEL) (listed : u∈s.graph.NODES) :
    RootShape root (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v left right)).graph := by
  obtain ⟨out,ho,hs⟩ := prior.2.2 u listed positive
  apply node_transfer root u v (DLDS.Compression.MixedEliminationContraction.replacement u v) s.graph _ prior zero positive same rfl rfl
  · refine ⟨DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.MixedEliminationContraction.replacement u v) out,?_,?_⟩
    · simp only [mdeState,DLDS.Compression.MixedEliminationContraction.rewrite,List.mem_eraseDups,List.mem_map]
      exact ⟨out,ho,rfl⟩
    · simp [DLDS.Compression.MixedEliminationContraction.rewriteDeduction,DLDS.Compression.MixedEliminationContraction.replaceEndpoint,hs]
  · intro e he eu ev
    refine ⟨DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.MixedEliminationContraction.replacement u v) e,?_,?_⟩
    · simp only [mdeState,DLDS.Compression.MixedEliminationContraction.rewrite,List.mem_eraseDups,List.mem_map]
      exact ⟨e,he,rfl⟩
    · simp [DLDS.Compression.MixedEliminationContraction.rewriteDeduction,DLDS.Compression.MixedEliminationContraction.replaceEndpoint,eu,ev]

theorem joint_shape (root : Vertex) (s : State) (u v : Vertex) (z : State)
    (prior : RootShape root s.graph) (zero : root.LEVEL=0) (same : u.LEVEL=v.LEVEL)
    (listed : u∈s.graph.NODES) (chosen : joint s u v=some z) : RootShape root z.graph := by
  simp only [joint,Bind.bind,Option.bind] at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error message => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption] at chosen
    repeat' first | contradiction | split at chosen | dsimp at chosen
    all_goals
      cases chosen
      exact recolour_shape root _ _ (fan_shape root s u v p prior zero same listed hp)

theorem prior_mde_shape (root : Vertex) (s : State) (u v : Vertex) (tag : DLDS.Compression.MdeTranscription.Rule) (d : Graph)
    (prior : RootShape root s.graph) (zero : root.LEVEL=0) (same : u.LEVEL=v.LEVEL)
    (listed : u∈s.graph.NODES) (chosen : DLDS.Compression.MixedEliminationContraction.applyPair s.graph u v=some (tag,d)) :
    RootShape root (mdeState s u v d).graph := by
  have positive : 0<u.LEVEL := by by_contra h; simp [DLDS.Compression.MixedEliminationContraction.applyPair,h] at chosen
  unfold DLDS.Compression.MixedEliminationContraction.applyPair at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals
    cases chosen
    exact mde_shape root s u v (edge u v 0 []) (edge u v 0 []) prior zero positive same listed

theorem extended_shape (root : Vertex) (s : State) (u v : Vertex) (z : State)
    (prior : RootShape root s.graph) (zero : root.LEVEL=0) (same : u.LEVEL=v.LEVEL)
    (listed : u∈s.graph.NODES) (chosen : mdeExtended s u v=some z) : RootShape root z.graph := by
  have positive : 0<u.LEVEL := by by_contra h; simp [mdeExtended,h] at chosen
  unfold mdeExtended at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals
    cases chosen
    exact mde_shape root s u v (edge u v 0 []) (edge u v 0 []) prior zero positive same listed

theorem next_shape (root : Vertex) (phase : Phase) (s : State) (u v : Vertex) (name : String) (z : State)
    (prior : RootShape root s.graph) (zero : root.LEVEL=0) (same : u.LEVEL=v.LEVEL)
    (listed : u∈s.graph.NODES) (chosen : next phase s u v=some (name,z)) : RootShape root z.graph := by
  cases phase with
  | mue =>
    simp only [next] at chosen
    split at chosen
    · rename_i p hp
      split at chosen
      · cases chosen
        exact deduction_shape root s.graph u v p prior zero (DLDS.Flow.Fusion.matched_pair _ _ _ _ hp).2.2.1 same
      · contradiction
    · cases h : joint s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact joint_shape root s u v out prior zero same listed h
  | mde =>
    simp only [next] at chosen
    split at chosen
    · rename_i tag d hp
      cases chosen
      exact prior_mde_shape root s u v tag d prior zero same listed hp
    · cases h : mdeExtended s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact extended_shape root s u v out prior zero same listed h

theorem action_shape (root : Vertex) (phase : Phase) (s : State) (u v : Vertex) (a : DLDS.Compression.Adaptive.Action s)
    (prior : RootShape root s.graph) (zero : root.LEVEL=0) (same : u.LEVEL=v.LEVEL)
    (listed : u∈s.graph.NODES) (chosen : action phase s u v=some a) : RootShape root a.next.graph := by
  unfold action at chosen
  cases h : next phase s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact next_shape root phase s u v name z prior zero same listed h
    · contradiction

theorem trace_shape {phase s z} (root : Vertex) (h : Trace phase s z)
    (prior : RootShape root s.graph) (zero : root.LEVEL=0) : RootShape root z.graph := by
  induction h with
  | refl => exact prior
  | @step s z u v rest a head chosen tail ih =>
    have pair := pending_pair phase s.graph u v (by rw [head]; simp)
    exact ih (action_shape root phase s u v a prior zero pair.2.2.2.1 pair.1 chosen)

def originalRoot (k : Nat) : Vertex :=
  (DLDS.Compression.HorizontalCompressionInput.encodeNDTreeAt (DLDS.Size.SharingFamily.tree k) 0 1).root

@[simp] theorem root_level (k : Nat) : (originalRoot k).LEVEL=0 :=
  DLDS.Compression.HorizontalCompressionInput.encodeNDTreeAt_root_level _ _ _

@[simp] theorem root_formula (k : Nat) : (originalRoot k).FORMULA=(DLDS.Size.SharingFamily.tree k).conclusion :=
  DLDS.Compression.HorizontalCompressionInput.encodeNDTreeAt_root_formula _ _ _

theorem initial_shape (k : Nat) : RootShape (originalRoot k) (initial k).graph := by
  refine ⟨DLDS.Compression.HorizontalCompressionInput.encodeNDTreeAt_root_mem_nodes _ _ _,?_,?_⟩
  · exact fun x hx zero => DLDS.Compression.CompressionInvariant.encoded_root_level_unique _ _ _ x hx zero
  · intro x hx positive
    rcases DLDS.Compression.HorizontalCompressionInput.encodeNDTreeAt_node_root_or_starts_edge
      (DLDS.Size.SharingFamily.tree k) 0 1 x hx with eq | edge
    · have zero : x.LEVEL=0 := by rw [eq]; exact root_level k
      omega
    · exact edge

theorem reached_shape {k phase s} (h : Reached k phase s) : RootShape (originalRoot k) s.graph := by
  cases h with
  | mue pref => exact trace_shape _ (inPhase_trace pref) (initial_shape k) (root_level k)
  | mde first _ _ second =>
    exact trace_shape _ (inPhase_trace second)
      (trace_shape _ (inPhase_trace first) (initial_shape k) (root_level k)) (root_level k)


theorem reached_root {k phase s} (h : Reached k phase s) :
    originalRoot k∈s.graph.NODES ∧ Graph.neighborhood.outgoing (originalRoot k) s.graph=[] ∧
    (originalRoot k).FORMULA=(DLDS.Size.SharingFamily.tree k).conclusion := by
  refine ⟨(reached_shape h).1,?_,root_formula k⟩
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro e he
  have pair : e∈s.graph.EDGES ∧ e.START=originalRoot k := by simpa [outgoing_eq_filter] using he
  have lev := (reached_geometry h).1 e pair.1
  rw [pair.2,root_level] at lev
  omega


end DLDS.Compression.SharingFamily.Prefix
