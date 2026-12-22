import DLDS.Flow.Grid.BranchingCompleteness

 

namespace DLDS.NonHamiltonicity.GraphProof.WitnessSize
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness
structure Line where
  context : List Formula
  conclusion : Formula
  cost : Nat
  deriving DecidableEq

inductive Follows (ls : List Line) : Line → Prop where
  | hyp {Γ a} : a∈Γ → Follows ls ⟨Γ,a,1⟩
  | intro {Γ a b k} : ⟨a::Γ,b,k⟩∈ls → Follows ls ⟨Γ,a >> b,k+1⟩
  | elim {Γ a b j k} : ⟨Γ,a >> b,j⟩∈ls → ⟨Γ,a,k⟩∈ls → Follows ls ⟨Γ,b,j+k+1⟩

inductive Script : List Line → Prop where
  | nil : Script []
  | snoc {ls l} : Script ls → Follows ls l → Script (ls++[l])


theorem Follows.lift {ls xs l} (h : Follows ls l) (sub : ls⊆xs) : Follows xs l := by
  cases h with
  | hyp used => exact .hyp used
  | intro m => exact .intro (sub m)
  | elim l r => exact .elim (sub l) (sub r)

theorem Script.append {ls xs} (l : Script ls) (r : Script xs) : Script (ls++xs) := by
  induction r with
  | nil => simpa using l
  | snoc _ rule ih => rw [←List.append_assoc];exact .snoc ih (rule.lift (List.subset_append_right ..))

def treeLine (Γ : List Formula) (t : DLDS.NaturalDeduction.Tree) : Line := ⟨Γ,t.conclusion,t.nodeCount⟩

def listing (Γ : List Formula) : DLDS.NaturalDeduction.Tree → List Line
  | .hyp a => [treeLine Γ (.hyp a)]
  | .intro a b t => listing (a::Γ) t ++ [treeLine Γ (.intro a b t)]
  | .elim a b t u => (listing Γ t ++ listing Γ u) ++ [treeLine Γ (.elim a b t u)]

theorem root_listed (Γ : List Formula) (t : DLDS.NaturalDeduction.Tree) : treeLine Γ t ∈ listing Γ t := by
  cases t <;> simp [listing]
theorem listing_length (Γ : List Formula) (t : DLDS.NaturalDeduction.Tree) : (listing Γ t).length=t.nodeCount := by
  induction t generalizing Γ <;> simp_all [listing,DLDS.NaturalDeduction.Tree.nodeCount,Nat.add_comm,Nat.add_left_comm]

theorem listing_valid (Γ : List Formula) (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true) (uses : t.dependencies⊆Γ) :
    Script (listing Γ t) := by
  induction t generalizing Γ with
  | hyp a => exact Script.snoc Script.nil (.hyp (uses List.mem_cons_self))
  | intro a b t ih =>
    obtain ⟨ht,hb⟩ := (show t.wellFormedB=true ∧ t.conclusion=b by simpa [DLDS.NaturalDeduction.Tree.wellFormedB] using wf)
    have inside : t.dependencies⊆a::Γ := by
      intro f hf;by_cases eq : f=a
      · simp [eq]
      · exact List.mem_cons_of_mem _ (uses (List.mem_eraseDups.mpr (List.mem_filter.mpr ⟨hf,bne_iff_ne.mpr eq⟩)))
    apply Script.snoc (ih _ ht inside)
    apply Follows.intro
    simpa [treeLine,hb] using root_listed (a::Γ) t
  | elim a b t u iht ihu =>
    simp only [DLDS.NaturalDeduction.Tree.wellFormedB,Bool.and_eq_true,beq_iff_eq] at wf
    obtain ⟨⟨⟨ht,hu⟩,hmaj⟩,hmin⟩ := wf
    have it := iht Γ ht (fun _ hf => uses (List.mem_eraseDups.mpr (List.mem_append_left _ hf)))
    have iu := ihu Γ hu (fun _ hf => uses (List.mem_eraseDups.mpr (List.mem_append_right _ hf)))
    apply Script.snoc (it.append iu)
    apply Follows.elim (a:=a)
    · apply List.mem_append_left
      simpa [treeLine,hmaj] using root_listed Γ t
    · apply List.mem_append_right
      simpa [treeLine,hmin] using root_listed Γ u


end DLDS.NonHamiltonicity.GraphProof.WitnessSize
