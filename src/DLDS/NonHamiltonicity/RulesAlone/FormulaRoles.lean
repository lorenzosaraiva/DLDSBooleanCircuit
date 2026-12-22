import DLDS.NonHamiltonicity.RulesAlone.RootValidity

/-!
The formulas at leaves and derived vertices of a generated tree have distinct roles. These
roles survive contraction and exclude hypothesis vertices from pending pairs of the first
phase.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open NonHamiltonicity NonHamiltonicity.GraphProof
open NonHamiltonicity.Constructions.HamiltonianEncoding
open Compression Compression.HorizontalCompressionInput Compression.SharingFamily

inductive Leaf (n : Nat) : Formula → Prop where
  | atom (i v : Nat) (bound : i ≤ n) : Leaf n (position i v)
  | allCases (i : Nat) : Leaf n (choices i (vertices n))
  | total (i : Nat) : Leaf n (totality i)
  | forbidden (i u j v : Nat) : Leaf n (position i u >> (position j v >> result))
  | copy (v : Nat) : Leaf n (position 1 v >> position (n+1) v)

inductive Head (n : Nat) : Formula → Prop where
  | resultHead : Head n result
  | part (i k : Nat) (lt : k < n) : Head n (choices i (vertices k))
  | side (i v : Nat) : Head n (position i v >> result)
  | closing (v : Nat) : Head n (position (n+1) v)

theorem choices_length {i j n m : Nat} (eq : choices i (vertices n) = choices j (vertices m)) :
    n = m := by
  cases n <;> cases m
  · rfl
  · cases (Formula.implication.inj eq).1
  · cases (Formula.implication.inj eq).1
  · have pos := (Formula.implication.inj (Formula.implication.inj eq).1).1
    exact ((position_eq_position ..).mp pos).2

theorem apart {n : Nat} {a b : Formula} (l : Leaf n a) (d : Head n b) : a ≠ b := by
  cases l <;> cases d
  all_goals first
    | exact position_ne_result _ _ | exact totality_ne_result _ | exact choices_ne_result _ _
    | exact position_ne_choices _ _ _ _ | exact fun h => (choices_ne_totality _ _ _) h.symm
    | exact choices_ne_position_imp _ _ _ _ _ | exact position_imp_ne_choices _ _ _ _ _
    | exact choices_ne_position _ _ _ _ | exact totality_ne_position _ _ _
    | solve | intro h; have := choices_length h; omega
    | solve | intro h; have := (position_eq_position ..).mp h; omega
    | solve | intro h; exact position_ne_result _ _ (Formula.implication.inj h).2
    | solve | intro h; cases (Formula.implication.inj h).2
    | solve | intro h; cases h

inductive Roles (n : Nat) : ProofTree → Prop where
  | hyp {a} (leaf : Leaf n a) : Roles n (.hyp a)
  | intro {a b t} (head : Head n (a >> b)) (body : Roles n t) : Roles n (.intro a b t)
  | elim {a b t u} (head : Head n b) (left : Roles n t) (right : Roles n u) :
      Roles n (.elim a b t u)

variable {n i u j v : Nat}

theorem roles_cases (i n k : Nat) (small : k ≤ n) (b : Nat → ProofTree) (hb : ∀ v, Roles n (b v))
    (p : ProofTree) (hp : Roles n p) : Roles n (applyCases i (vertices k) p b) := by
  induction k generalizing p with
  | zero => exact .elim .resultHead hp (.hyp (.total i))
  | succ k ih =>
    rw [vertices,applyCases]
    exact ih (by omega) _ (.elim (.part i k (by omega)) hp (hb _))

theorem roles_full (i n : Nat) (b : Nat → ProofTree) (hb : ∀ v, Roles n (b v)) :
    Roles n (caseTree i (vertices n) b) :=
  roles_cases i n n le_rfl b hb _ (.hyp (.allCases i))

theorem roles_obstruction (bound : i ≤ n) :
    Roles n (obstruction i u j v) :=
  .elim (.side j v) (.hyp (.forbidden i u j v)) (.hyp (.atom i u bound))

theorem roles_branch (e : Nat → Nat → Bool) (n : Nat) (pos : 1 ≤ n) (fuel : Nat)
    (xs : List Nat) (u : Nat) (len : xs.length+fuel+1=n) :
    Roles n (branch e n fuel xs u) := by
  induction fuel generalizing xs u with
  | zero =>
    exact .intro (.side _ _) (.elim .resultHead (roles_obstruction le_rfl)
      (.elim (.closing _) (.hyp (.copy _)) (.hyp (.atom 1 _ pos))))
  | succ k ih =>
    rw [branch]
    refine .intro (.side _ _) (roles_full _ _ _ ?_)
    intro v
    split
    · rename_i mem
      have lt := List.idxOf_lt_length_of_mem mem
      simp only [List.length_append,List.length_singleton] at lt
      exact roles_obstruction (by omega)
    · split
      · exact ih _ _ (by simp; omega)
      · exact roles_obstruction (by omega)

theorem roles_body (e : Nat → Nat → Bool) (n : Nat) (pos : 1 ≤ n) : Roles n (body e n) :=
  roles_full 1 n _ (fun v => roles_branch e n pos _ [] v (by simp; omega))

def Mark (n k : Nat) (x : Vertex) : Prop :=
  (x.HYPOTHESIS = true → k ≤ x.LEVEL ∧ Leaf n x.FORMULA) ∧
  (x.HYPOTHESIS = false → k ≤ x.LEVEL → Head n x.FORMULA)

def Marks (n k : Nat) (g : Graph) : Prop := ∀ v ∈ g.NODES, Mark n k v

theorem marked_body {b : ProofTree} (h : Roles n b) (l num k : Nat) (above : k ≤ l) :
    (∀ x ∈ (encodeNDTreeAt b l num).nodes, Mark n k x) ∧
    (∀ e ∈ (encodeNDTreeAt b l num).edges, Head n e.END.FORMULA) := by
  induction h generalizing l num with
  | hyp leaf =>
    exact ⟨fun x hx => by obtain rfl := List.mem_singleton.mp hx;exact ⟨fun _ => ⟨above,leaf⟩,by simp⟩,
      fun _ h => (List.not_mem_nil h).elim⟩
  | intro head _ ih =>
    obtain ⟨nodes,edges⟩ := ih (l+1) (num+1) (by omega)
    constructor
    · intro x hx
      rcases List.mem_cons.mp hx with rfl|h
      · exact ⟨by simp,fun _ _ => head⟩
      · exact nodes _ h
    · intro e he
      rcases List.mem_cons.mp he with rfl|h
      · exact head
      · exact edges _ h
  | @elim a b t u head _ _ left right =>
    obtain ⟨ln,le⟩ := left (l+1) (num+1) (by omega)
    obtain ⟨rn,re⟩ := right (l+1) (encodeNDTreeAt t (l+1) (num+1)).next (by omega)
    constructor
    · intro x hx
      simp only [encodeNDTreeAt,List.mem_cons,List.mem_append] at hx
      rcases hx with rfl|h|h
      · exact ⟨by simp,fun _ _ => head⟩
      · exact ln _ h
      · exact rn _ h
    · intro e he
      simp only [encodeNDTreeAt,List.mem_cons,List.mem_append] at he
      rcases he with rfl|rfl|h|h
      · exact head
      · exact head
      · exact le _ h
      · exact re _ h

theorem marked_tree {b : ProofTree} (h : Roles n b) (ctx : List Formula) (l num : Nat) :
    (∀ x ∈ (encodeNDTreeAt (closeOver ctx b) l num).nodes, Mark n (l+ctx.length) x) ∧
    (∀ e ∈ (encodeNDTreeAt (closeOver ctx b) l num).edges, l+ctx.length ≤ e.END.LEVEL →
       Head n e.END.FORMULA) := by
  induction ctx generalizing l num with
  | nil =>
    obtain ⟨nodes,edges⟩ := marked_body h l num l le_rfl
    exact ⟨nodes,fun _ he _ => edges _ he⟩
  | cons a xs ih =>
    obtain ⟨nodes,edges⟩ := ih (l+1) (num+1)
    rw [List.length_cons,show l+(xs.length+1)=l+1+xs.length by omega]
    constructor
    · intro x hx
      simp only [closeOver,encodeNDTreeAt,List.mem_cons] at hx
      rcases hx with rfl|hx
      · exact ⟨by simp,fun _ high => by change l+1+xs.length ≤ l at high;omega⟩
      · exact nodes _ hx
    · intro e he high
      simp only [closeOver,encodeNDTreeAt,List.mem_cons] at he
      rcases he with rfl|he
      · change l+1+xs.length ≤ l at high;omega
      · exact edges _ he high

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open NonHamiltonicity NonHamiltonicity.GraphProof NonHamiltonicity.Constructions.HamiltonianEncoding
open Compression Compression.Fusion Compression.SharingFamily Compression.Ancestry
open Compression.HorizontalCompressionInput Compression.MixedEliminationContraction

variable {n k : Nat} {s y : State} {d g : Graph} {u v : Vertex} {ph : Phase}
    {act : Adaptive.Action s} {t : ProofTree}

theorem marks_move (h : Marks n k d) {fresh : Vertex}
    (mark : Mark n k fresh)
    (shape : g.NODES = (d.NODES.filter fun x => x != v).map fun x => if x == u then fresh else x) :
    Marks n k g := by
  intro x hx
  rw [shape] at hx
  obtain ⟨z,hz,rfl⟩ := List.mem_map.mp hx
  split
  · exact mark
  · exact h z (List.mem_filter.mp hz).1

theorem fresh_mark (a : Mark n k u) (b : Mark n k v)
    (lev : u.LEVEL = v.LEVEL) (same : u.FORMULA = v.FORMULA) :
    Mark n k (Contraction.replacement u v) := by
  constructor
  · intro hyp
    change (u.HYPOTHESIS || v.HYPOTHESIS) = true at hyp
    rcases Bool.or_eq_true_iff.mp hyp with hu|hv
    · exact a.1 hu
    · change k ≤ u.LEVEL ∧ Leaf n u.FORMULA
      rw [lev,same]; exact b.1 hv
  · intro no
    change (u.HYPOTHESIS || v.HYPOTHESIS) = false at no
    have hu : u.HYPOTHESIS = false := by simp_all
    exact a.2 hu

theorem joint_nodes (h : joint s u v = some y) :
    y.graph.NODES = (s.graph.NODES.filter fun x => x != v).map fun x =>
      if x == u then Contraction.replacement u v else x := by
  simp only [joint,Bind.bind,Option.bind] at h
  cases hp : Fan.plan s u v with
  | error msg => simp [hp,Except.toOption] at h
  | ok p =>
    simp only [hp,Except.toOption] at h
    repeat' first | contradiction | split at h | dsimp at h
    all_goals cases h; rfl

theorem marks_preserved (h : Marks n k s.graph)
    (mem : (u,v) ∈ pending ph s.graph) (go : rulesStep ph s u v = .ok act) :
    Marks n k act.next.graph := by
  obtain ⟨hu,hv,diff,lev,same⟩ := pending_pair _ _ _ _ mem
  have fresh := fresh_mark (h _ hu) (h _ hv) lev same
  rcases origin ⟨hu,diff,lev,same⟩ go with sched|⟨p,_,eq⟩
  · cases ph with
    | mde =>
      obtain ⟨l,r,model⟩ := Existence.action_model _ _ _ _ sched
      have mark : Mark n k (MixedEliminationContraction.replacement u v) :=
        ⟨fun _ => (h _ hu).1 (Uniform.pure_empty model.2.1).1, fun no => by cases no⟩
      rw [model.1]
      exact marks_move (u:=u) (v:=v) h mark rfl
    | mue =>
      apply marks_move (u:=u) (v:=v) h fresh
      unfold AncestrySchedule.action at sched
      cases q : AncestrySchedule.next .mue s u v with
      | none => simp [q] at sched
      | some result =>
        obtain ⟨name,z⟩ := result
        simp only [q,Bind.bind,Option.bind] at sched
        split at sched
        · cases sched
          simp only [AncestrySchedule.next] at q
          split at q
          · split at q
            · cases q; rfl
            · contradiction
          · cases j : joint s u v with
            | none => simp [j] at q
            | some m =>
              simp only [j,Option.map_some,Option.some.injEq,Prod.mk.injEq] at q
              obtain ⟨_,rfl⟩ := q
              exact joint_nodes j
        · contradiction
  · rw [eq]; exact marks_move (u:=u) (v:=v) h fresh rfl

def Separated (g : Graph) : Prop :=
  ∀ x ∈ g.NODES, x.HYPOTHESIS = true →
    ∀ y ∈ g.NODES, x.LEVEL = y.LEVEL → x.FORMULA = y.FORMULA →
      y.HYPOTHESIS = true ∧ incoming g y = []

theorem separated (b : ProofTree) (ctx : List Formula) (src : t = closeOver ctx b)
    (roles : Roles n b) (wf : t.wellFormedB = true) (cl : t.dependencies = [])
    (r : Reach t s) : Separated s.graph := by
  obtain ⟨f,c⟩ := (frame_of_reach src wf cl r).incidence
  obtain ⟨marks,ends⟩ := marked_tree roles ctx 0 1
  have start : Marks n (0+ctx.length) (ndTreeToGraph t) := by rw [src]; exact marks
  have now : Marks n (0+ctx.length) s.graph := by
    clear f c
    induction r with
    | start => exact start
    | move _ hp ha ih => exact marks_preserved ih hp ha
  intro x hx hyp y hy lev form
  obtain ⟨hi,leaf⟩ := (now _ hx).1 hyp
  rw [lev] at hi
  rw [form] at leaf
  constructor
  · cases flag : y.HYPOTHESIS with
    | true => rfl
    | false => exact (apart leaf ((now _ hy).2 flag hi) rfl).elim
  · rw [incoming,List.filter_eq_nil_iff]
    intro e he dest
    obtain ⟨a,ha,_,endAt⟩ := c.back e he
    have eq : y = f a.END := (beq_iff_eq.mp dest).symm.trans endAt
    rw [eq,c.level] at hi
    rw [eq,c.form] at leaf
    rw [src] at ha
    exact apart leaf (ends _ ha hi) rfl

theorem family_separated (src : GeneratedFamily t) (r : Reach t s) : Separated s.graph := by
  obtain ⟨wf,cl,_⟩ := generated_tree_properties src
  obtain ⟨g,inst,nc,kind⟩ := src
  have roles := roles_body (@adjacency g inst) g.n (by have := g.atLeastThree;omega)
  rcases kind with eq|eq|eq
  · exact separated _ _ eq roles wf cl r
  · exact separated _ _ eq roles wf cl r
  · exact separated _ _ eq roles wf cl r

theorem no_mue_hypothesis (src : GeneratedFamily t) (r : Reach t s)
    (mem : (u,v) ∈ pending .mue s.graph) : u.HYPOTHESIS = false ∧ v.HYPOTHESIS = false := by
  obtain ⟨hu,hv,_,lev,form⟩ := pending_pair _ _ _ _ mem
  have sep := family_separated src r
  have eligible := Uniform.mue_pair_eligible _ _ _ mem
  constructor
  · apply Bool.eq_false_iff.mpr
    intro flag
    obtain ⟨a,b⟩ := sep u hu flag v hv lev form
    exact eligible ⟨Uniform.pure_of_empty flag (sep u hu flag u hu rfl rfl).2,Uniform.pure_of_empty a b⟩
  · apply Bool.eq_false_iff.mpr
    intro flag
    obtain ⟨a,b⟩ := sep v hv flag u hu lev.symm form.symm
    exact eligible ⟨Uniform.pure_of_empty a b,Uniform.pure_of_empty flag (sep v hv flag v hv rfl rfl).2⟩

end DLDS.NonHamiltonicity.RulesAlone
