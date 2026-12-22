import DLDS.Compression.CompactForm.Incidence

/-!
A map between the vertices before and after contraction carries each deduction to an edge with
the mapped endpoints. The boundary conditions for ordinary, marked and joint contractions give
this map in each case.
-/

namespace DLDS.NonHamiltonicity.RulesAlone.EdgeMapProof
open Compression Compression.Fusion Compression.SharingFamily Compression.HorizontalCompressionInput Flow

def Goes (f : Vertex → Vertex) (e b : Deduction) : Prop :=
  b.START = f e.START ∧ b.END = f e.END

def Sends (f : Vertex → Vertex) (e b : Deduction) : Prop :=
  Goes f e b ∧ (b.DEPENDENCY = [] ∨ b.DEPENDENCY = e.DEPENDENCY)

structure OnNodes (g h : Graph) (f : Vertex → Vertex) : Prop where
  nodes : ∀ x ∈ g.NODES, f x ∈ h.NODES
  form : ∀ x, (f x).FORMULA = x.FORMULA
  level : ∀ x, (f x).LEVEL = x.LEVEL
  hyp : ∀ x, x.HYPOTHESIS = true → (f x).HYPOTHESIS = true

structure Cover (g h : Graph) (f : Vertex → Vertex) : Prop extends OnNodes g h f where
  forth : ∀ e ∈ g.EDGES, ∃ b ∈ h.EDGES, Sends f e b
  back : ∀ b ∈ h.EDGES, ∃ e ∈ g.EDGES, Goes f e b

variable {g h k : Graph} {f j : Vertex → Vertex}

theorem Cover.chain (a : Cover g h f) (b : Cover h k j) : Cover g k (j ∘ f) := by
  refine ⟨⟨fun x hx => b.nodes _ (a.nodes _ hx),fun x => (b.form _).trans (a.form x),
    fun x => (b.level _).trans (a.level x),fun x hx => b.hyp _ (a.hyp _ hx)⟩,?_,?_⟩
  · intro e he
    obtain ⟨z,hz,⟨s,t⟩,lab⟩ := a.forth _ he
    obtain ⟨w,hw,⟨s',t'⟩,lab'⟩ := b.forth _ hz
    refine ⟨w,hw,⟨s'.trans (congrArg j s),t'.trans (congrArg j t)⟩,?_⟩
    rcases lab' with l|l
    · exact .inl l
    · rw [l]; exact lab
  · intro e he
    obtain ⟨z,hz,s,t⟩ := b.back _ he
    obtain ⟨w,hw,s',t'⟩ := a.back _ hz
    exact ⟨w,hw,s.trans (congrArg j s'),t.trans (congrArg j t')⟩

end DLDS.NonHamiltonicity.RulesAlone.EdgeMapProof

namespace DLDS.NonHamiltonicity.RulesAlone.EdgeMapProof
open Compression Compression.MixedEliminationContraction Compression.Fusion Compression.SharingFamily

structure Boundary (d : Graph) (u v : Vertex) (p : Contraction.Plan) : Prop where
  left : p.leftOutgoing = outgoing d u
  right : outgoing d v = [p.rightOutgoing]
  common : p.edgeCase = true → ∀ e ∈ p.leftOutgoing, e.END = p.rightOutgoing.END

variable {d : Graph} {u v : Vertex} {p : Contraction.Plan}

theorem ordinary (h : Contraction.plan d u v = .ok p) : Boundary d u v p := by
  have b := Flow.Fusion.matched_boundary d u v p h
  exact ⟨b.outgoingLeft,b.outgoingRight,fun hc => (Preservation.common_target d u v p h hc).2⟩

theorem restore (d : Graph) (x : Vertex) :
    (outgoing (EmptyRoute.mark d) x).map (EmptyRoute.unmark d) = outgoing d x := by
  have same : (fun e => (EmptyRoute.markEdge d e).START == x) = (fun e => e.START == x) := by
    funext e; unfold EmptyRoute.markEdge; split <;> rfl
  simp only [outgoing,EmptyRoute.mark,List.filter_map,Function.comp_def,same,List.map_map]
  refine List.map_congr_left (g:=id) ?_ |>.trans (List.map_id _)
  intro e he
  exact EmptyRoute.unmark_mark _ _ (List.mem_filter.mp he).1

theorem restoreEnd (d : Graph) (e : Deduction) : (EmptyRoute.unmark d e).END = e.END := by
  unfold EmptyRoute.unmark; split <;> rfl

theorem marked (h : EmptyRoute.plan d u v = .ok p) : Boundary d u v p := by
  cases hp : Contraction.plan (EmptyRoute.mark d) u v with
  | error msg => simp [EmptyRoute.plan,hp,Except.map] at h
  | ok q =>
    simp only [EmptyRoute.plan,hp,Except.map,Except.ok.injEq] at h
    subst p
    have b := ordinary hp
    constructor
    · exact (congrArg (List.map (EmptyRoute.unmark d)) b.left).trans (restore d u)
    · rw [←restore d v,b.right]; rfl
    · intro h e he
      obtain ⟨a,ha,rfl⟩ := List.mem_map.mp he
      change _ = (EmptyRoute.unmark d q.rightOutgoing).END
      rw [restoreEnd,restoreEnd]; exact b.common h _ ha

theorem untouched (es : List Deduction) (u : Vertex) (r : Deduction)
    (ne : r.START ≠ u) (y : Vertex) :
    ((es.map fun e => if e == r then {e with END := y} else e).filter fun e => e.START == u)
      = es.filter (fun e => e.START == u) := by
  induction es with
  | nil => rfl
  | cons e es ih =>
    by_cases eq : e = r
    · subst e; simp only [List.map_cons,List.filter_cons,ih,beq_self_eq_true,if_true]
      simp [ne]
    · simp only [List.map_cons,List.filter_cons,ih,beq_eq_false_iff_ne.mpr eq,Bool.false_eq_true,if_false]

theorem usingPlan (matcher : Graph → Vertex → Vertex → Except String Contraction.Plan)
    (ok : ∀ {g x y q}, matcher g x y = .ok q → Boundary g x y q)
    (ne : u ≠ v) (h : DistinctUses.distinctPlanUsing matcher d u v = .ok p) :
    Boundary d u v p := by
  unfold DistinctUses.distinctPlanUsing at h
  split at h <;> try contradiction
  rename_i ro hout
  simp only [Bind.bind,Except.bind] at h
  split at h <;> try contradiction
  rename_i q hq
  split at h <;> try contradiction
  rename_i notCommon
  cases h
  have hv : ro ∈ outgoing d v := by rw [hout]; simp
  have start := ((Fan.outgoing_member _ _ _).mp hv).2
  refine ⟨(ok hq).left.trans (untouched _ _ _ (by rw [start]; exact ne.symm) _),hout,?_⟩
  exact fun hc => (notCommon hc).elim

theorem separate (ne : u ≠ v) (h : DistinctUses.distinctPlan d u v = .ok p) :
    Boundary d u v p := by
  unfold DistinctUses.distinctPlan at h
  split at h
  · cases h; exact usingPlan _ (fun h => ordinary h) ne (by assumption)
  · exact usingPlan _ (fun h => marked h) ne h

end DLDS.NonHamiltonicity.RulesAlone.EdgeMapProof

namespace DLDS.NonHamiltonicity.RulesAlone.EdgeMapProof
open Compression Compression.Fusion Compression.SharingFamily
open Compression.MixedEliminationContraction

structure Pair (d : Graph) (u v : Vertex) : Prop where
  hu : u ∈ d.NODES
  ne : u ≠ v
  lev : u.LEVEL = v.LEVEL
  form : u.FORMULA = v.FORMULA

variable {d : Graph} {u v : Vertex} {p : Contraction.Plan}

theorem atLeft (u v : Vertex) : location u v u = Contraction.replacement u v := by
  simp [location,replaceEndpoint]

theorem atRight (u v : Vertex) : location u v v = Contraction.replacement u v := by
  simp [location,replaceEndpoint]

theorem atNew (u v : Vertex) :
    location u v (Contraction.replacement u v) = Contraction.replacement u v := by
  simp [location,replaceEndpoint]

theorem headEq (b : Boundary d u v p) (mode : p.edgeCase = true) :
    (p.leftOutgoing.headD p.rightOutgoing).END = p.rightOutgoing.END := by
  cases h : p.leftOutgoing with
  | nil => rfl
  | cons e es => exact b.common mode e (by simp [h])

theorem commonUse (b : Boundary d u v p) (mode : p.edgeCase = true) :
    edge (Contraction.replacement u v) (location u v p.rightOutgoing.END) 0 [] ∈
      (Contraction.rewrite d u v p).EDGES := by
  simp only [Contraction.rewrite,mode,ite_true,List.mem_eraseDups,List.mem_map,List.mem_append]
  refine ⟨edge (Contraction.replacement u v) (p.leftOutgoing.headD p.rightOutgoing).END 0 [],
    .inr List.mem_cons_self,?_⟩
  rw [headEq b mode]
  simp [rewriteDeduction,location,replaceEndpoint]

theorem send (a : Pair d u v) (b : Boundary d u v p) (e : Deduction) (he : e ∈ d.EDGES) :
    ∃ z ∈ (Contraction.rewrite d u v p).EDGES, Sends (location u v) e z := by
  cases mode : p.edgeCase
  · exact ⟨_,Flow.Fusion.mapped_edge_member d u v p mode a.ne b.left b.right e he,
      ⟨rfl,rfl⟩,.inr (by simp [transportDeduction,transportUse,mode])⟩
  · by_cases hl : e.START = u
    · have here : e ∈ p.leftOutgoing := by
        rw [b.left]; exact (Fan.outgoing_member _ _ _).mpr ⟨he,hl⟩
      exact ⟨_,commonUse b mode,⟨by rw [hl,atLeft],by rw [b.common mode e here]⟩,.inl rfl⟩
    by_cases hr : e.START = v
    · have here := (Fan.outgoing_member d v e).mpr ⟨he,hr⟩
      rw [b.right,List.mem_singleton] at here
      exact ⟨_,commonUse b mode,⟨by rw [hr,atRight],by rw [here]⟩,.inl rfl⟩
    refine ⟨rewriteDeduction u v (Contraction.replacement u v) e,?_,⟨rfl,rfl⟩,.inr rfl⟩
    exact List.mem_eraseDups.mpr (List.mem_map.mpr
      ⟨e,List.mem_append_left _ (List.mem_filter.mpr ⟨he,by simp [hl,hr]⟩),rfl⟩)

theorem prior (b : Boundary d u v p) (e : Deduction)
    (he : e ∈ (Contraction.rewrite d u v p).EDGES) :
    ∃ z ∈ d.EDGES, Goes (location u v) z e := by
  have r : p.rightOutgoing ∈ outgoing d v := by rw [b.right]; simp
  obtain ⟨mr,sr⟩ := (Fan.outgoing_member _ _ _).mp r
  have rightEdge (k dep) :
      ∃ z ∈ d.EDGES, Goes (location u v) z
        (rewriteDeduction u v (Contraction.replacement u v)
          (edge (Contraction.replacement u v) p.rightOutgoing.END k dep)) := by
    refine ⟨_,mr,?_,rfl⟩
    rw [sr,atRight]; exact atNew u v
  simp only [Contraction.rewrite,List.mem_eraseDups,List.mem_map,List.mem_append] at he
  obtain ⟨raw,kept|added,rfl⟩ := he
  · exact ⟨raw,(List.mem_filter.mp kept).1,rfl,rfl⟩
  · split at added
    · rename_i mode
      obtain rfl := List.mem_singleton.mp added
      rw [headEq b mode]; exact rightEdge _ _
    · rcases List.mem_append.mp added with left|right
      · obtain ⟨z,hz,rfl⟩ := List.mem_map.mp left
        rw [b.left] at hz
        obtain ⟨mz,sz⟩ := (Fan.outgoing_member _ _ _).mp hz
        refine ⟨_,mz,?_,rfl⟩
        rw [sz,atLeft]; exact atNew u v
      · obtain rfl := List.mem_singleton.mp right
        exact rightEdge _ _

theorem deduction_cover {s : State} (a : Pair s.graph u v) (b : Boundary s.graph u v p) :
    Cover s.graph (Ancestry.deduction s u v p).graph (location u v) :=
  ⟨⟨fun _ hx => Preservation.mapped_node _ _ _ _ _ a.hu a.ne hx,location_formula _ _ a.form,
    Fan.location_level _ _ a.lev,Flow.Fusion.mapped_hypothesis _ _⟩,send a b,prior b⟩

theorem mde_cover {s : State} (a : Pair s.graph u v) (l r : Deduction) :
    Cover s.graph (mdeState s u v (rewrite s.graph u v l r)).graph (mdeLoc u v) := by
  refine ⟨⟨fun x => Preservation.mde_node s u v x l r a.hu a.ne,
    mde_formula _ _ a.form,fun x => SharingFamily.Prefix.mde_level u v x a.lev,mde_hypothesis _ _⟩,
    fun e he => ⟨_,(Ancestry.mde_mapping s u v l r).member e he,⟨rfl,rfl⟩,.inr rfl⟩,?_⟩
  intro b hb
  simp only [mdeState,rewrite,List.mem_eraseDups,List.mem_map] at hb
  obtain ⟨e,he,rfl⟩ := hb
  exact ⟨e,he,rfl,rfl⟩

end DLDS.NonHamiltonicity.RulesAlone.EdgeMapProof

namespace DLDS.NonHamiltonicity.RulesAlone.EdgeMapProof
open Compression Compression.Fusion Compression.SharingFamily
open Compression.SharingFamily.Preservation MixedEliminationContraction

variable {s z : State} {u v : Vertex} {p : Fan.Plan} {e : Deduction}

theorem freshSelected (b : Fan.Presentation s.graph u v p) {es : List Deduction}
    (head : p.common = e :: es) :
    fanEdge u v p p.freshUse = rewriteDeduction u v (Contraction.replacement u v) e := by
  have here : e ∈ p.common := head ▸ List.mem_cons_self
  rw [b.groups] at here
  obtain ⟨mem,dest⟩ := List.mem_filter.mp here
  have left := ((Fan.outgoing_member _ _ _).mp (b.prior ▸ mem)).2
  have right := ((Fan.outgoing_member s.graph v p.freshUse).mp (by rw [b.fresh]; simp)).2
  have col : p.channel = e.COLOUR := by simpa [head] using b.channel
  have lab : p.label = e.DEPENDENCY := by simpa [head] using b.label
  simp only [fanEdge,beq_self_eq_true,if_true]
  change _ = edge (location u v e.START) (location u v e.END) e.COLOUR e.DEPENDENCY
  rw [left,right,Fan.location_same,beq_iff_eq.mp dest,col,lab]

theorem fan_cover (a : Pair s.graph u v) (b : Fan.Presentation s.graph u v p)
    {es : List Deduction} (head : p.common = e :: es) :
    Cover s.graph (JointRecolour.apply (Fan.applyPlan s u v p)
      (rewriteDeduction u v (Contraction.replacement u v) e)).graph (location u v) := by
  let t := rewriteDeduction u v (Contraction.replacement u v) e
  have mapped := Ancestry.fan_mapping s u v p b
  have ends (i : Deduction) : Goes (location u v) i (JointRecolour.edgeMap t (fanEdge u v p i)) :=
    ⟨(JointRecolour.edgeMap_start ..).trans (mapped.start i),
     (JointRecolour.edgeMap_end ..).trans (mapped.finish i)⟩
  refine ⟨⟨fun x => fan_node s u v x p a.hu a.ne,location_formula _ _ a.form,
    Fan.location_level _ _ a.lev,Flow.Fusion.mapped_hypothesis _ _⟩,?_,?_⟩
  · intro i hi
    refine ⟨JointRecolour.edgeMap t (fanEdge u v p i),
      List.mem_eraseDups.mpr (List.mem_map.mpr ⟨_,mapped.member i hi,rfl⟩),ends i,?_⟩
    by_cases eq : i = p.freshUse
    · subst i
      have same : fanEdge u v p p.freshUse = t := freshSelected b head
      exact .inl (by simp [JointRecolour.edgeMap,same])
    · unfold JointRecolour.edgeMap
      split
      · exact .inl rfl
      · exact .inr (by simp [fanEdge,eq,rewriteDeduction])
  · intro i hi
    simp only [JointRecolour.apply,JointRecolour.graph,List.mem_eraseDups,List.mem_map] at hi
    obtain ⟨j,hj,rfl⟩ := hi
    obtain ⟨k,hk,rfl⟩ := fan_preimage s u v p a.ne b _ hj
    exact ⟨_,hk,ends k⟩

theorem joint_cover (a : Pair s.graph u v) (chosen : joint s u v = some z) :
    Cover s.graph z.graph (location u v) := by
  simp only [joint,Bind.bind,Option.bind] at chosen
  cases hp : Fan.plan s u v with
  | error msg => simp [hp,Except.toOption] at chosen
  | ok p =>
    cases hc : p.common with
    | nil => simp [hp,Except.toOption,hc] at chosen
    | cons e es =>
      simp only [hp,Except.toOption,hc] at chosen
      repeat' first | contradiction | split at chosen | dsimp at chosen
      all_goals cases chosen; exact fan_cover a (Fan.plan_presentation _ _ _ _ hp) hc

end DLDS.NonHamiltonicity.RulesAlone.EdgeMapProof
