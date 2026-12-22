import DLDS.Flow.Validity.Bridges.Derivability
import DLDS.NaturalDeduction.Ordinary.Deduction
import DLDS.Size.Limits.SoundnessBounds.JustifiedDeduction

 

section
namespace DLDS.Size.OrdinaryDeduction

def Uses : Rule → Nat → Prop
  | .assumption, _ => False
  | .discharge _ i, j => j = i
  | .apply i j, k => k = i ∨ k = j

def PremiseEdge (rows : List Row) (p c : Nat) : Prop :=
  ∃ r k, rows[c]? = some r ∧ Uses r.rule k ∧ p = c + 1 + k

theorem local_at {rows : List Row} (ok : Ordered rows) {c : Nat} {r : Row}
    (atRow : rows[c]? = some r) : Local (rows.drop (c+1)) r := by
  induction ok generalizing c with
  | nil => simp at atRow
  | @cons older head prior loc ih =>
    cases c with
    | zero =>
      have eq : head = r := by simpa using atRow
      subst r
      simpa using loc
    | succ c =>
      apply ih
      simpa using atRow

theorem uses_lookup {older : List Row} {r : Row} {k : Nat}
    (loc : Local older r) (use : Uses r.rule k) : ∃ z, older[k]? = some z := by
  cases tag : r.rule with
  | assumption => simp [tag,Uses] at use
  | discharge a i =>
    simp only [tag,Uses] at use
    subst k
    obtain ⟨p,hp,_⟩ := (by simpa only [Local,tag] using loc :
      ∃ p, older[i]? = some p ∧ r.formula = .implication a p.formula ∧ r.support = p.support.erase a)
    exact ⟨p,hp⟩
  | apply i j =>
    simp only [tag,Uses] at use
    simp only [Local,tag] at loc
    obtain ⟨p,q,hp,hq,_⟩ := loc
    rcases use with h|h <;> subst k
    · exact ⟨p,hp⟩
    · exact ⟨q,hq⟩

theorem edge_decreases {rows p c} (e : PremiseEdge rows p c) : c < p := by
  obtain ⟨_,k,_,_,eq⟩ := e
  omega

theorem edge_in_bounds {rows p c} (ok : Ordered rows) (e : PremiseEdge rows p c) :
    p < rows.length := by
  obtain ⟨r,k,hc,used,rfl⟩ := e
  obtain ⟨z,hz⟩ := uses_lookup (local_at ok hc) used
  have h := (List.getElem?_eq_some_iff.mp hz).1
  rw [List.length_drop] at h
  omega


theorem edge_tran_decreases {rows p c} (path : Relation.TransGen (PremiseEdge rows) p c) :
    c < p := by
  induction path with
  | single e => exact edge_decreases e
  | tail _ e ih => exact lt_trans (edge_decreases e) ih

inductive Ancestor (rows : List Row) (root : Nat) : Nat → Prop
  | self : Ancestor rows root root
  | premise {p c} : PremiseEdge rows p c → Ancestor rows root c → Ancestor rows root p

theorem ancestor_ge {rows root v} (mem : Ancestor rows root v) : root ≤ v := by
  induction mem with
  | self => exact le_rfl
  | premise e _ ih => exact le_trans ih (Nat.le_of_lt (edge_decreases e))

/-- Filters the finite set of row indices by the ancestor relation at the supplied root. -/
noncomputable def cone (rows : List Row) (root : Nat) : Finset Nat := by
  classical
  exact (Finset.range rows.length).filter (Ancestor rows root)

theorem mem_cone {rows root v} (ok : Ordered rows) (hr : root < rows.length) :
    v ∈ cone rows root ↔ Ancestor rows root v := by
  classical
  simp only [cone,Finset.mem_filter,Finset.mem_range]
  refine ⟨And.right,fun h => ⟨?_,h⟩⟩
  cases h with
  | self => exact hr
  | premise e _ => exact edge_in_bounds ok e

theorem cone_card_le (rows : List Row) (root : Nat) : (cone rows root).card ≤ rows.length := by
  classical
  simpa [cone] using Finset.card_filter_le (s := Finset.range rows.length) (Ancestor rows root)

theorem induced_sink_iff {rows root v} (ok : Ordered rows) (hr : root < rows.length)
    (vIn : v ∈ cone rows root) :
    (∀ c ∈ cone rows root, ¬ PremiseEdge rows v c) ↔ v = root := by
  have mem := (mem_cone ok hr).mp vIn
  constructor
  · intro sink
    cases mem with
    | self => rfl
    | premise e a => exact False.elim (sink _ ((mem_cone ok hr).mpr a) e)
  · rintro rfl c hc e
    have ge := ancestor_ge ((mem_cone ok hr).mp hc)
    have lt := edge_decreases e
    omega

theorem premise_mem_cone {rows root p c} (ok : Ordered rows) (hr : root < rows.length)
    (mem : c ∈ cone rows root) (e : PremiseEdge rows p c) : p ∈ cone rows root :=
  (mem_cone ok hr).mpr (.premise e ((mem_cone ok hr).mp mem))

def Discharges (rule : Rule) (x : Formula) : Prop :=
  match rule with
  | .discharge a _ => a = x
  | _ => False

inductive Undischarged (rows : List Row) (x : Formula) : Nat → Prop
  | leaf {v r} : rows[v]? = some r → r.rule = .assumption → r.formula = x →
    Undischarged rows x v
  | step {p c r} : Undischarged rows x p → PremiseEdge rows p c →
    rows[c]? = some r → ¬ Discharges r.rule x → Undischarged rows x c

theorem undischarged_support {rows : List Row} {x : Formula} {v : Nat}
    (ok : Ordered rows) (path : Undischarged rows x v) :
    ∃ r, rows[v]? = some r ∧ x ∈ r.support := by
  induction path with
  | @leaf v r hv tag hx =>
    have loc := local_at ok hv
    simp only [Local,tag] at loc
    exact ⟨r,hv,by simp [loc,hx]⟩
  | @step p c r _ edge atRow no ih =>
    obtain ⟨z,hz,member⟩ := ih
    obtain ⟨r',k,hr,uses,idx⟩ := edge
    rw [atRow] at hr
    cases hr
    have loc := local_at ok atRow
    have atPrior : (rows.drop (c+1))[k]? = some z := by
      rw [List.getElem?_drop,← idx]; exact hz
    refine ⟨r,atRow,?_⟩
    cases tag : r.rule with
    | assumption => simp [tag,Uses] at uses
    | discharge a i =>
      simp only [Uses,tag] at uses
      subst k
      simp only [Local,tag] at loc
      obtain ⟨r₁,h₁,_,e⟩ := loc
      rw [atPrior] at h₁
      cases h₁
      have ne : x ≠ a := fun eq => no (by simp [Discharges,tag,eq])
      exact e ▸ Finset.mem_erase.mpr ⟨ne,member⟩
    | apply i j =>
      simp only [Local,tag] at loc
      obtain ⟨r₁,r₂,h₁,h₂,_,e⟩ := loc
      simp only [Uses,tag] at uses
      rcases uses with hk|hk <;> subst k
      · rw [atPrior] at h₁
        cases h₁
        exact e ▸ Finset.mem_union_left _ member
      · rw [atPrior] at h₂
        cases h₂
        exact e ▸ Finset.mem_union_right _ member

/-- Requires ordered rows with the given goal at the root, a predecessor-closed cone whose only terminal row is that root, an acyclic premise relation and no undischarged assumption there. -/
def RootedAt (goal : Formula) (rows : List Row) (root : Nat) : Prop :=
  Ordered rows ∧ (∃ r, rows[root]? = some r ∧ r.formula = goal) ∧
  root ∈ cone rows root ∧
  (∀ v ∈ cone rows root, (∀ c ∈ cone rows root, ¬PremiseEdge rows v c) ↔ v = root) ∧
  (∀ p c, c ∈ cone rows root → PremiseEdge rows p c → p ∈ cone rows root) ∧
  (∀ v, ¬Relation.TransGen (PremiseEdge rows) v v) ∧
  ∀ x, ¬Undischarged rows x root

theorem rooted_erasure {xs goal} (ded : DLDS.NonHamiltonicity.GraphProof.WitnessSize.Deduction xs) (mem : ([],goal) ∈ xs) :
    ∃ rows root, RootedAt goal rows root ∧ (cone rows root).card ≤ xs.length := by
  obtain ⟨rows,ok,len,mapped⟩ := erase_contexts ded
  obtain ⟨r,memR,form,sub⟩ := mapped _ mem
  obtain ⟨root,atRoot⟩ := List.mem_iff_getElem?.mp memR
  have hr := (List.getElem?_eq_some_iff.mp atRoot).1
  refine ⟨rows,root,⟨ok,⟨r,atRoot,form⟩,(mem_cone ok hr).mpr .self,
    fun v hv => induced_sink_iff ok hr hv,fun _ _ hc e => premise_mem_cone ok hr hc e,
    fun v cycle => (Nat.lt_irrefl v) (edge_tran_decreases cycle),?_⟩,len ▸ cone_card_le rows root⟩
  intro x path
  obtain ⟨p,hp,hx⟩ := undischarged_support ok path
  rw [atRoot] at hp
  cases hp
  exact List.not_mem_nil (sub _ hx)

theorem subset_package_rooted {goal pkg}
    (pass : DLDS.Size.Witness.verifyGoal goal (DLDS.Encoding.encode pkg) = true) :
    ∃ rows root, RootedAt goal rows root ∧ (cone rows root).card ≤
      1 + _root_.DLDS.Size.routeCount pkg.certificate * (5 + 5 * _root_.DLDS.Size.routeCount pkg.certificate) := by
  obtain ⟨xs,ded,mem,cap⟩ := DLDS.NonHamiltonicity.GraphProof.WitnessSize.verified_to_deduction pass
  obtain ⟨rows,root,closed,le⟩ := rooted_erasure ded mem
  exact ⟨rows,root,closed,le_trans le cap⟩

/-- Acceptance of the encoded package gives a rooted ordinary deduction of the goal and the stated size bound on its cone. -/
theorem _root_.DLDS.Size.DagProof.of_package {goal pkg}
    (pass : DLDS.Flow.verifyGoal goal (DLDS.Encoding.encode pkg) = true) :
    ∃ rows root, RootedAt goal rows root ∧ (cone rows root).card ≤
      1 + _root_.DLDS.Size.routeCount pkg.certificate * (5 + 5 * _root_.DLDS.Size.routeCount pkg.certificate) :=
  subset_package_rooted (DLDS.Flow.DerivedProductions.same_bits pass)


end DLDS.Size.OrdinaryDeduction

end
section
namespace DLDS.Size.OrdinaryDeduction

/-- A lower bound on formula vertices in the selected rooted ordinary deduction. -/
def RootedLowerBound (g : Formula) (L : Nat) : Prop :=
  ∀ rows root, RootedAt g rows root → L ≤ (cone rows root).card

theorem rooted_line_bound {g p L}
    (lower : RootedLowerBound g L)
    (ok : DLDS.Size.Witness.verifyGoal g (DLDS.Encoding.encode p) = true ∨
          DLDS.Flow.verifyGoal g (DLDS.Encoding.encode p) = true) :
    L ≤ 1 + _root_.DLDS.Size.routeCount p.certificate * (5 + 5 * _root_.DLDS.Size.routeCount p.certificate) := by
  have accepted := ok.elim id DLDS.Flow.DerivedProductions.same_bits
  obtain ⟨rows,root,proof,small⟩ := subset_package_rooted accepted
  exact (lower rows root proof).trans small


/-- For a package passing either goal verifier, a rooted proof lower bound is at most `11 * (r + 1)^2`, where `r` is the stored route count. -/
theorem _root_.DLDS.Size.DagProof.route_lower_bound {g p L}
    (lower : RootedLowerBound g L)
    (ok : DLDS.Size.Witness.verifyGoal g (DLDS.Encoding.encode p) = true ∨
          DLDS.Flow.verifyGoal g (DLDS.Encoding.encode p) = true) :
    L ≤ 11 * (_root_.DLDS.Size.routeCount p.certificate + 1)^2 := by
  refine (rooted_line_bound lower ok).trans ?_
  nlinarith only [Nat.zero_le (_root_.DLDS.Size.routeCount p.certificate),
    Nat.zero_le ((_root_.DLDS.Size.routeCount p.certificate)^2)]

end DLDS.Size.OrdinaryDeduction

end
