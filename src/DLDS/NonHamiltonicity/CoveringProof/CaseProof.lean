import DLDS.NonHamiltonicity.CoveringProof.Formula

 

namespace DLDS.NonHamiltonicity.Covering
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.Encoding.StoredPayload DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding

def weightsFit (B : Nat) : DLDS.NaturalDeduction.Tree → Prop
  | .hyp f => formulaWeight f≤B
  | .intro f g t => formulaWeight (f >> g)≤B ∧ weightsFit B t
  | .elim _ g t u => formulaWeight g≤B ∧ weightsFit B t ∧ weightsFit B u

theorem fit_conclusion {t : DLDS.NaturalDeduction.Tree} {B} (h : weightsFit B t) : formulaWeight t.conclusion≤B := by
  cases t with
  | hyp => exact h
  | intro => exact h.1
  | elim => exact h.1

theorem fit_vocabulary {t : DLDS.NaturalDeduction.Tree} {B} (fit : weightsFit B t) :
    ∀f∈DLDS.Compression.CoherentQuotient.vocabulary t, formulaWeight f≤B := by
  have inside (s : DLDS.NaturalDeduction.Tree) (good : weightsFit B s) (l k : Nat) (v : Vertex)
      (hv : v∈(encodeNDTreeAt s l k).nodes) : formulaWeight v.FORMULA≤B := by
    induction s generalizing l k with
    | hyp a => obtain rfl := List.mem_singleton.mp hv; exact good
    | intro a b s ih =>
      rcases List.mem_cons.mp hv with rfl|below
      · exact good.1
      · exact ih good.2 _ _ below
    | elim a b s t ihs iht =>
      rcases List.mem_cons.mp hv with rfl|below
      · exact good.1
      · rcases List.mem_append.mp below with left|right
        · exact ihs good.2.1 _ _ left
        · exact iht good.2.2 _ _ right
  intro f hf
  obtain ⟨v,hv,rfl⟩ := List.mem_map.mp (List.mem_toFinset.mp hf)
  exact inside _ fit 0 1 v hv

def Available (Γ : List Formula) (B : Nat) (f : Formula) := f∈Γ ∧ formulaWeight f≤B

theorem Available.under {Γ B f} (h : Available Γ B f) (a : Formula) : Available (a::Γ) B f :=
  ⟨List.mem_cons_of_mem a h.1,h.2⟩

structure Checked (Γ : List Formula) (B : Nat) (t : DLDS.NaturalDeduction.Tree) (f : Formula) : Prop where
  formed : t.wellFormedB=true
  conclusion : t.conclusion=f
  uses : ∀ a∈t.dependencies, a∈Γ
  weights : weightsFit B t

theorem Checked.hyp {Γ B a} (h : Available Γ B a) : Checked Γ B (.hyp a) a :=
  ⟨rfl,rfl,fun _ mem => List.mem_singleton.mp mem ▸ h.1,h.2⟩

theorem Checked.intro {Γ B a b t} (h : Checked (a::Γ) B t b) (size : formulaWeight (a >> b)≤B) :
    Checked Γ B (.intro a b t) (a >> b) := by
  refine ⟨by simp [DLDS.NaturalDeduction.Tree.wellFormedB,h.formed,h.conclusion],rfl,?_,size,h.weights⟩
  intro f mem
  have both := List.mem_filter.mp (List.mem_eraseDups.mp mem)
  exact (List.mem_cons.mp (h.uses f both.1)).resolve_left (bne_iff_ne.mp both.2)

theorem Checked.elim {Γ B a b t u} (major : Checked Γ B t (a >> b)) (minor : Checked Γ B u a) :
    Checked Γ B (.elim a b t u) b := by
  refine ⟨by simp [DLDS.NaturalDeduction.Tree.wellFormedB,major.formed,minor.formed,major.conclusion,minor.conclusion],rfl,?_,?_,major.weights,minor.weights⟩
  · intro f mem
    exact (List.mem_append.mp (List.mem_eraseDups.mp mem)).elim (major.uses _) (minor.uses _)
  · have wt := fit_conclusion major.weights
    rw [major.conclusion] at wt
    change 1+formulaWeight a+formulaWeight b≤B at wt
    omega

theorem member_weight (xs : List Formula) (tail f : Formula) (hf : f∈xs) :
    formulaWeight f ≤ formulaWeight (chain xs tail) := by
  induction xs with
  | nil => simp at hf
  | cons a xs ih =>
    rcases List.mem_cons.mp hf with rfl|later
    · change _ ≤ 1+formulaWeight f+formulaWeight (chain xs tail); omega
    · have b := ih later
      change _ ≤ 1+formulaWeight a+formulaWeight (chain xs tail); omega

theorem tail_weight (xs : List Formula) (tail : Formula) : formulaWeight tail ≤ formulaWeight (chain xs tail) := by
  induction xs with
  | nil => exact le_rfl
  | cons a xs ih => change _ ≤ 1+formulaWeight a+formulaWeight (chain xs tail); omega

theorem fit_close (xs : List Formula) (t : DLDS.NaturalDeduction.Tree) (B : Nat) (good : weightsFit B t)
    (cap : formulaWeight (chain xs t.conclusion)≤B) : weightsFit B (closeOver xs t) := by
  induction xs with
  | nil => exact good
  | cons a xs ih =>
    have eq := closeOver_conclusion xs t
    rw [curry_eq_chain] at eq
    change 1+formulaWeight a+formulaWeight (chain xs t.conclusion)≤B at cap
    exact ⟨by change 1+formulaWeight a+formulaWeight (closeOver xs t).conclusion≤B; rwa [eq],
      ih ((tail_weight [a] (chain xs t.conclusion)).trans cap)⟩

def applyAlternatives (p : Nat → Formula) (marker : Nat) : List Nat → DLDS.NaturalDeduction.Tree → (Nat → DLDS.NaturalDeduction.Tree) → DLDS.NaturalDeduction.Tree
  | [], major, _ => .elim (totality marker) result major (.hyp (totality marker))
  | i::is, major, branches => applyAlternatives p marker is
      (.elim (p i >> result) (alternatives p marker is) major (branches i)) branches

def splitTree (p : Nat → Formula) (marker : Nat) (indices : List Nat) (branches : Nat → DLDS.NaturalDeduction.Tree) : DLDS.NaturalDeduction.Tree :=
  applyAlternatives p marker indices (.hyp (alternatives p marker indices))
    (fun i => .intro (p i) result (branches i))

theorem split_checked {Γ B} (p : Nat → Formula) (m : Nat) (is : List Nat) (branches : Nat → DLDS.NaturalDeduction.Tree)
    (casesH : Available Γ B (alternatives p m is)) (mark : Available Γ B (totality m))
    (steps : ∀i∈is, Available (p i::Γ) B (p i) → Checked (p i::Γ) B (branches i) result) :
    Checked Γ B (splitTree p m is branches) result := by
  have H (xs : List Nat) (major : DLDS.NaturalDeduction.Tree) (fs : Nat → DLDS.NaturalDeduction.Tree)
      (h : Checked Γ B major (alternatives p m xs)) (hs : ∀i∈xs, Checked Γ B (fs i) (p i >> result)) :
      Checked Γ B (applyAlternatives p m xs major fs) result := by
    induction xs generalizing major with
    | nil => exact Checked.elim h (.hyp mark)
    | cons i xs ih =>
      exact ih _ (Checked.elim h (hs i List.mem_cons_self)) (fun j hj => hs j (List.mem_cons_of_mem _ hj))
  apply H _ _ _ (.hyp casesH)
  intro i hi
  have size := (member_weight _ (totality m >> result) _ (List.mem_map.mpr ⟨i,hi,rfl⟩ :
    (p i >> result) ∈ is.map (fun i => p i >> result))).trans casesH.2
  have sub : formulaWeight (p i)≤B := by change 1+formulaWeight (p i)+formulaWeight result≤B at size; omega
  exact (steps i hi ⟨List.mem_cons_self,sub⟩).intro size

theorem split_nodes (p : Nat → Formula) (m : Nat) (is : List Nat) (branches : Nat → DLDS.NaturalDeduction.Tree)
    (L : Nat) (each : ∀i∈is, (branches i).nodeCount≤L) :
    (splitTree p m is branches).nodeCount ≤ 3+is.length*(L+2) := by
  have aux (xs : List Nat) (major : DLDS.NaturalDeduction.Tree) (hs : ∀i∈xs,(branches i).nodeCount≤L) :
      (applyAlternatives p m xs major (fun i => .intro (p i) result (branches i))).nodeCount ≤
        major.nodeCount+2+xs.length*(L+2) := by
    induction xs generalizing major with
    | nil => simp [applyAlternatives,DLDS.NaturalDeduction.Tree.nodeCount]
    | cons i xs ih =>
      have b := ih (.elim (p i >> result) (alternatives p m xs) major (.intro (p i) result (branches i))) (fun j hj => hs j (List.mem_cons_of_mem _ hj))
      have b' := hs i List.mem_cons_self
      simp only [applyAlternatives,DLDS.NaturalDeduction.Tree.nodeCount,List.length_cons,Nat.add_mul,one_mul] at b ⊢
      omega
  exact aux _ _ each

def positionSplit (i n : Nat) (branches : Nat → DLDS.NaturalDeduction.Tree) : DLDS.NaturalDeduction.Tree :=
  caseTree i (vertices n) (fun v => .intro (position i v) result (branches v))

theorem position_split_eq (i n : Nat) (branches : Nat → DLDS.NaturalDeduction.Tree) :
    positionSplit i n branches = splitTree (position i) i (vertices n) branches := by
  have same (vs : List Nat) (major : DLDS.NaturalDeduction.Tree) (bs : Nat → DLDS.NaturalDeduction.Tree) :
      applyCases i vs major bs=applyAlternatives (position i) i vs major bs := by
    induction vs generalizing major with
    | nil => rfl
    | cons v vs ih => exact ih _
  exact same _ _ _

end DLDS.NonHamiltonicity.Covering
