import DLDS.Flow.Grid.NaturalDeduction.GridDerivations
import DLDS.Flow.Grid.NaturalDeduction.GridSoundness

 

namespace DLDS.Flow.AuthorizedGeneratorClosure

theorem dependencies_nodup (t : DLDS.NaturalDeduction.Tree) : t.dependencies.Nodup := by
  cases t with
  | hyp a => simp [DLDS.NaturalDeduction.Tree.dependencies]
  | intro a b p => exact DLDS.Flow.Semantic.List.eraseDups_nodup' _
  | elim a b m n => exact DLDS.Flow.Semantic.List.eraseDups_nodup' _


def falseAtoms : Formula → Prop
  | .atom _ => False
  | .implication a b => falseAtoms a → falseAtoms b

theorem derives_falseAtoms {context : List Formula} {formula : Formula}
    (derivation : DLDS.NaturalDeduction.Derives context formula) (assumptions : ∀ a ∈ context, falseAtoms a) : falseAtoms formula := by
  induction derivation with
  | hyp member => exact assumptions _ member
  | @intro context a b premise ih =>
    intro ha
    apply ih
    intro f member
    rcases List.mem_cons.mp member with rfl | member
    · exact ha
    · exact assumptions f member
  | elim major minor ihm ihn => exact ihm assumptions (ihn assumptions)

theorem atomic_body_open (body : DLDS.NaturalDeduction.Tree) (formed : body.wellFormedB = true)
    (q : String) (atomic : body.conclusion = .atom q) : body.dependencies ≠ [] := by
  intro empty
  have derivation := body.derives_dependencies formed
  rw [empty,atomic] at derivation
  exact derives_falseAtoms derivation (by simp)


end DLDS.Flow.AuthorizedGeneratorClosure
