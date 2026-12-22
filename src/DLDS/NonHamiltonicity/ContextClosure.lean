import DLDS.Flow.Grid.BranchingCompleteness

 


namespace DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness

def curry : List Formula → Formula → Formula
  | [], result => result
  | alpha :: rest, result => alpha >> curry rest result

def closeOver : List Formula → DLDS.NaturalDeduction.Tree → DLDS.NaturalDeduction.Tree
  | [], body => body
  | alpha :: rest, body =>
      let inner := closeOver rest body
      .intro alpha inner.conclusion inner

def closeDependencies (body : DLDS.NaturalDeduction.Tree) : DLDS.NaturalDeduction.Tree := closeOver body.dependencies body

theorem closeOver_conclusion (context : List Formula) (body : DLDS.NaturalDeduction.Tree) :
    (closeOver context body).conclusion = curry context body.conclusion := by
  induction context with
  | nil => rfl
  | cons alpha rest ih =>
      change alpha >> (closeOver rest body).conclusion = alpha >> curry rest body.conclusion
      rw [ih]

theorem closeOver_wellFormed (context : List Formula) (body : DLDS.NaturalDeduction.Tree)
    (wellFormed : body.wellFormedB = true) :
    (closeOver context body).wellFormedB = true := by
  induction context with
  | nil => exact wellFormed
  | cons alpha rest ih => simp [closeOver, DLDS.NaturalDeduction.Tree.wellFormedB, ih]

theorem mem_closeOver_dependencies (context : List Formula) (body : DLDS.NaturalDeduction.Tree)
    (formula : Formula) :
    formula ∈ (closeOver context body).dependencies ↔
      formula ∈ body.dependencies ∧ formula ∉ context := by
  induction context with
  | nil => simp [closeOver]
  | cons alpha rest ih =>
      simp only [closeOver, DLDS.NaturalDeduction.Tree.dependencies, List.mem_eraseDups, List.mem_filter]
      rw [ih]
      simp only [bne_iff_ne, List.mem_cons, not_or]
      tauto

theorem closeDependencies_closed (body : DLDS.NaturalDeduction.Tree) :
    (closeDependencies body).dependencies = [] := by
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro formula member
  have conflict := (mem_closeOver_dependencies body.dependencies body formula).mp member
  exact conflict.2 conflict.1

theorem closeDependencies_wellFormed (body : DLDS.NaturalDeduction.Tree)
    (wellFormed : body.wellFormedB = true) :
    (closeDependencies body).wellFormedB = true :=
  closeOver_wellFormed body.dependencies body wellFormed

theorem closeDependencies_conclusion (body : DLDS.NaturalDeduction.Tree) :
    (closeDependencies body).conclusion = curry body.dependencies body.conclusion :=
  closeOver_conclusion body.dependencies body


theorem closeOver_nodeCount (context : List Formula) (body : DLDS.NaturalDeduction.Tree) :
    (closeOver context body).nodeCount = body.nodeCount + context.length := by
  induction context with
  | nil => simp [closeOver]
  | cons alpha rest ih => simp [closeOver, DLDS.NaturalDeduction.Tree.nodeCount, ih, Nat.add_assoc]

theorem closeOver_height (context : List Formula) (body : DLDS.NaturalDeduction.Tree) :
    (closeOver context body).height = body.height + context.length := by
  induction context with
  | nil => simp [closeOver]
  | cons alpha rest ih => simp [closeOver, DLDS.NaturalDeduction.Tree.height, ih, Nat.add_assoc]

end DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
