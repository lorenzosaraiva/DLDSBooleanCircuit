import DLDS.Flow.Certificate.ContextCertificate.TreeContexts
import DLDS.NonHamiltonicity.GraphProof.EmptyProof

 

namespace DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Size.CrossCertificate DLDS.Flow.ProductionFlow
theorem layer_has_port (t : DLDS.NaturalDeduction.Tree) (d : Nat) (s : DLDS.NaturalDeduction.Tree) (member : s ∈ layer t d) :
 ∃ p : Ports t, depth t p=d ∧ (treeSpec t).formula p=s.conclusion := by
 induction d generalizing t with
 | zero =>
   simp only [layer,List.mem_singleton] at member
   subst s
   refine ⟨rootPort t,?_,?_⟩ <;> cases t <;> rfl
 | succ d ih =>
   cases t with
   | hyp a => simp [layer] at member
   | intro a b t =>
     obtain ⟨p,hp,eq⟩ := ih t member
     exact ⟨some p,by simpa only [depth] using congrArg (·+1) hp,eq⟩
   | elim a b t u =>
     rcases List.mem_append.mp member with hl | hr
     · obtain ⟨p,hp,eq⟩ := ih t hl
       exact ⟨some (.inl p),by simpa only [depth] using congrArg (·+1) hp,eq⟩
     · obtain ⟨p,hp,eq⟩ := ih u hr
       exact ⟨some (.inr p),by simpa only [depth] using congrArg (·+1) hp,eq⟩

theorem formula_layer_le_width (t : DLDS.NaturalDeduction.Tree) (d : Nat) (f : Formula) :
 (formulaContexts t d f).card ≤ _root_.DLDS.Size.contextWidth t := by
 by_cases empty : formulaContexts t d f=∅
 · simp [empty]
 · obtain ⟨ctx,hctx⟩ := Finset.nonempty_iff_ne_empty.mpr empty
   rw [layer_contexts] at hctx
   obtain ⟨s,hs,eq⟩ := List.mem_map.mp (List.mem_toFinset.mp hctx)
   obtain ⟨p,hp,eqp⟩ := layer_has_port t d s (List.mem_filter.mp hs).1
   have formula : (treeSpec t).formula p=f :=
     eqp.trans (beq_iff_eq.mp (List.mem_filter.mp hs).2)
   simpa only [hp,formula] using DLDS.Size.ContextCertificate.occurrence_width t p

theorem close_formula_layer (t : DLDS.NaturalDeduction.Tree) (ctx : List Formula) (d : Nat) (f : Formula) :
 formulaContexts (DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding.closeOver ctx t) (ctx.length+d) f =
 formulaContexts t d f := by
 induction ctx with
 | nil => simp [DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding.closeOver]
 | cons a ctx ih =>
   simpa only [List.length_cons,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm,
     DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding.closeOver,formulaContexts] using ih

end DLDS.NonHamiltonicity.GraphProof
