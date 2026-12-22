import DLDS.Size.Limits.WitnessSize.Lemmas

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.FlowBranchingGridBridge
namespace DLDS.NonHamiltonicity.GraphProof.WitnessSize
/-- The three natural-deduction origins of a single production step. -/
structure ProductionRules (P Q : Vertex → _root_.DLDS.Flow.Routes.Route → Prop) : Prop where
  source (v : Vertex) (residual : ColourPath) : Q v (_root_.DLDS.Flow.normalizeDep [v.FORMULA],residual)
  intro (v u : Vertex) (r : _root_.DLDS.Flow.Routes.Route) (a b : Formula) : v.FORMULA=(a >> b) → u.FORMULA=b →
    P u r → ∀w, Q v (depRemove r.1 a,w)
  elim (d : Graph) (v major minor : Vertex) : (major,minor)∈elimPairsAt d v →
    ∀l r, P minor l → P major r → ∀w, Q v (mergeDependencies l.1 r.1,w)


end DLDS.NonHamiltonicity.GraphProof.WitnessSize

end
section
namespace DLDS.NonHamiltonicity.GraphProof.WitnessSize
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.FlowBranchingGridBridge DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.Flow.Certificate
open DLDS.Encoding.StoredPayload DLDS.Flow.OnGraph DLDS.Compression.HorizontalCompressionInput

def storedEntries (c : _root_.DLDS.Flow.Certificate) := c.rows.flatMap fun row => row.2.map fun r => (row.1,r)

theorem stored_entries_length (c : _root_.DLDS.Flow.Certificate) : (storedEntries c).length=_root_.DLDS.Size.routeCount c := by
  simp [storedEntries,_root_.DLDS.Size.routeCount,List.length_flatMap]

theorem lookup_entry {c : _root_.DLDS.Flow.Certificate} {v r} (m : r∈_root_.DLDS.Flow.Certificate.row c v) : (v,r)∈storedEntries c := by
  unfold _root_.DLDS.Flow.Certificate.row DLDS.Flow.Kernel.lookup _root_.DLDS.Flow.Routes.Rows.lookup? at m
  cases eq : c.rows.find? (fun e => e.1 == v) with
  | none => simp [eq] at m
  | some row =>
    have listed := List.mem_of_find?_eq_some eq
    have vertex := List.find?_some eq
    have label : row.1=v := beq_iff_eq.mp vertex
    exact List.mem_flatMap.mpr ⟨row,listed,List.mem_map.mpr ⟨r,by simpa [eq] using m,by rw [label]⟩⟩

def bank (d : _root_.Graph) (c : _root_.DLDS.Flow.Certificate) :=
  (storedEntries c).filter (fun e => decide (e.1∈d.NODES ∧ e.2∈_root_.DLDS.Flow.Certificate.row c e.1))

theorem bank_mem {d c v r} : (v,r)∈bank d c ↔ v∈d.NODES ∧ r∈_root_.DLDS.Flow.Certificate.row c v := by
  constructor
  · intro h;exact of_decide_eq_true (List.mem_filter.mp h).2
  · intro h;exact List.mem_filter.mpr ⟨lookup_entry h.2,decide_eq_true h⟩

theorem bank_length (d c) : (bank d c).length≤_root_.DLDS.Size.routeCount c :=
  (List.length_filter_le ..).trans_eq (stored_entries_length c)

abbrev Entry := Vertex × _root_.DLDS.Flow.Routes.Route
def layer (d : _root_.Graph) (xs : List Entry) (k : Nat) := xs.filter (fun e => countAbove d e.1 == k)
def schedule (d : _root_.Graph) (xs : List Entry) : Nat → List Entry
  | 0 => []
  | k+1 => schedule d xs k ++ layer d xs k

theorem scheduled {d xs e k} : e∈schedule d xs k ↔ e∈xs ∧ countAbove d e.1<k := by
  induction k with
  | zero => simp [schedule]
  | succ k ih =>
    simp only [schedule,List.mem_append,ih,layer,List.mem_filter,beq_iff_eq]
    constructor
    · rintro (⟨a,b⟩|⟨a,b⟩) <;> exact ⟨a,by omega⟩
    · rintro ⟨a,b⟩;by_cases h : countAbove d e.1=k
      · exact Or.inr ⟨a,h⟩
      · exact Or.inl ⟨a,by omega⟩

theorem schedule_size (d xs k) :
    (schedule d xs k).length=(xs.filter (fun e => decide (countAbove d e.1<k))).length := by
  induction k with
  | zero => simp [schedule]
  | succ k ih =>
    rw [schedule,List.length_append,ih]
    clear ih
    unfold layer
    induction xs with
    | nil => simp
    | cons x xs sub =>
      by_cases small : countAbove d x.1<k
      · simp [small,show countAbove d x.1 ≠ k by omega,show countAbove d x.1 ≤ k by omega] at *;omega
      · by_cases same : countAbove d x.1=k
        · simp [same] at *;omega
        · simp [small,same,show ¬countAbove d x.1 ≤ k by omega] at *;omega

def routeLine (v : Vertex) (r : _root_.DLDS.Flow.Routes.Route) : Line := ⟨r.1,v.FORMULA,0⟩
def lineOf (e : Entry) := routeLine e.1 e.2

theorem earlier_rules (ls : List Line) :
    ProductionRules (fun v r => routeLine v r∈ls) (fun v r => ContextStep ls r.1 v.FORMULA) where
  source v _ := .hyp (by simp)
  intro v u r a b shape premise prev _ := by
    rw [shape]
    refine .intro (u:=routeLine u r) prev premise ?_
    intro f used
    by_cases eq : f=a
    · simp [eq]
    · exact List.mem_cons_of_mem _ (by simpa [depRemove,List.removeAll,eq] using used)
  elim d v major minor pair l r left right _ := by
    refine .elim (u:=routeLine major r) (v:=routeLine minor l) right left (elimPairsAt_formula d v major minor pair) rfl ?_ ?_
    · intro f hf;exact mem_normalizeDep.mpr (List.mem_append_right _ hf)
    · intro f hf;exact mem_normalizeDep.mpr (List.mem_append_left _ hf)

theorem ContextStep.lift {ls more Γ f} (h : ContextStep ls Γ f) (inc : ls⊆more) : ContextStep more Γ f := by
  cases h with
  | hyp m => exact .hyp m
  | intro mem eq sub => exact .intro (inc mem) eq sub
  | elim l r a b c d => exact .elim (inc l) (inc r) a b c d

theorem attach_lines {ls} (proof : ContextProof ls) (extra : List Line)
    (rules : ∀l∈extra, ContextStep ls l.context l.conclusion) : ContextProof (ls++extra) := by
  induction extra generalizing ls with
  | nil => simpa using proof
  | cons a tail ih =>
    have next := proof.snoc (rules a List.mem_cons_self)
    have h := ih next (fun l hl => (rules l (List.mem_cons_of_mem _ hl)).lift (List.subset_append_left ..))
    simpa using h


end DLDS.NonHamiltonicity.GraphProof.WitnessSize

end
section
namespace DLDS.NonHamiltonicity.GraphProof.WitnessSize
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Encoding.StoredPayload DLDS.Compression.HorizontalCompressionInput DLDS.Flow.Certificate

abbrev Judgement := List Formula × Formula
def statement (l : Line) : Judgement := (l.context,l.conclusion)

inductive Inference (preceding : List Judgement) : Judgement → Prop where
  | hyp {Γ a} : a∈Γ → Inference preceding (Γ,a)
  | intro {Γ a b} : (a::Γ,b)∈preceding → Inference preceding (Γ,a >> b)
  | elim {Γ a b} : (Γ,a >> b)∈preceding → (Γ,a)∈preceding → Inference preceding (Γ,b)

inductive Deduction : List Judgement → Prop where
  | nil : Deduction []
  | append {xs s} : Deduction xs → Inference xs s → Deduction (xs++[s])

theorem erase_cost {ls} (ok : Script ls) : Deduction (ls.map statement) := by
  induction ok with
  | nil => exact .nil
  | @snoc xs l _ h ih =>
    rw [List.map_append];apply Deduction.append ih
    cases h with
    | hyp m => exact .hyp m
    | intro m => exact .intro (List.mem_map_of_mem (f:=statement) m)
    | elim l r => exact .elim (List.mem_map_of_mem (f:=statement) l) (List.mem_map_of_mem (f:=statement) r)


end DLDS.NonHamiltonicity.GraphProof.WitnessSize

end
