import DLDS.Size.Limits.WitnessSize.StoredSequents

 

namespace DLDS.Size.OrdinaryDeduction
open DLDS.NonHamiltonicity.GraphProof.WitnessSize

/-- Premise numbers index the strictly older part of the vertex list. -/
inductive Rule where
  | assumption
  | discharge (formula : Formula) (premise : Nat)
  | apply (major minor : Nat)

structure Row where
  formula : Formula
  support : Finset Formula
  rule : Rule

def Local (older : List Row) (r : Row) : Prop :=
  match r.rule with
  | .assumption => r.support = {r.formula}
  | .discharge a i => ∃ p, older[i]? = some p ∧
    r.formula = .implication a p.formula ∧ r.support = p.support.erase a
  | .apply i j => ∃ p q, older[i]? = some p ∧ older[j]? = some q ∧
    p.formula = .implication q.formula r.formula ∧ r.support = p.support ∪ q.support

inductive Ordered : List Row → Prop where
  | nil : Ordered []
  | cons {older r} : Ordered older → Local older r → Ordered (r :: older)

def Represents (r : Row) (s : Judgement) : Prop :=
  r.formula = s.2 ∧ ∀ x ∈ r.support, x ∈ s.1

theorem rule_erasure {older : List Row} {xs : List Judgement}
    (mapped : ∀ s ∈ xs, ∃ r ∈ older, Represents r s)
    {s : Judgement} (rule : Inference xs s) :
    ∃ r, Local older r ∧ Represents r s := by
  cases rule with
  | @hyp Γ a mem =>
    exact ⟨⟨a,{a},.assumption⟩,rfl,rfl,by simpa using mem⟩
  | @intro Γ a b mem =>
    obtain ⟨p,hp,eq,sub⟩ := mapped _ mem
    obtain ⟨i,hi⟩ := List.mem_iff_getElem?.mp hp
    refine ⟨⟨.implication a b,p.support.erase a,.discharge a i⟩,⟨p,hi,by rw [eq],rfl⟩,rfl,?_⟩
    intro x hx
    obtain ⟨hne,hx⟩ := Finset.mem_erase.mp hx
    exact (List.mem_cons.mp (sub x hx)).resolve_left hne
  | @elim Γ a b major minor =>
    obtain ⟨p,hp,ep,sp⟩ := mapped _ major
    obtain ⟨q,hq,eq,sq⟩ := mapped _ minor
    obtain ⟨i,hi⟩ := List.mem_iff_getElem?.mp hp
    obtain ⟨j,hj⟩ := List.mem_iff_getElem?.mp hq
    refine ⟨⟨b,p.support ∪ q.support,.apply i j⟩,⟨p,q,hi,hj,by rw [ep,eq],rfl⟩,rfl,?_⟩
    intro x hx
    exact (Finset.mem_union.mp hx).elim (sp x) (sq x)

theorem erase_contexts {xs : List Judgement} (ded : Deduction xs) :
    ∃ rows, Ordered rows ∧ rows.length = xs.length ∧
      ∀ s ∈ xs, ∃ r ∈ rows, Represents r s := by
  induction ded with
  | nil => exact ⟨[],.nil,rfl,by simp⟩
  | @append xs s ded rule ih =>
    obtain ⟨older,ok,size,mapped⟩ := ih
    obtain ⟨r,localRule,rep⟩ := rule_erasure mapped rule
    refine ⟨r::older,.cons ok localRule,by simp [size],?_⟩
    intro j hj
    rcases List.mem_append.mp hj with prior|last
    · obtain ⟨z,hz,hrep⟩ := mapped j prior
      exact ⟨z,List.mem_cons_of_mem _ hz,hrep⟩
    · obtain rfl := List.mem_singleton.mp last
      exact ⟨r,List.mem_cons_self,rep⟩


end DLDS.Size.OrdinaryDeduction
