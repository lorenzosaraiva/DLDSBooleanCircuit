import DLDS.NonHamiltonicity.CoveringProof.ShortTrees
import DLDS.Size.Limits.WitnessSize.Lemmas

 

namespace DLDS.NonHamiltonicity.GraphProof.WitnessSize
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.Covering DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.Encoding.StoredPayload
open DLDS.Compression.HorizontalCompressionInput DLDS.NonHamiltonicity

def scriptNodes (L : Nat) := 1+L*(lineBudget L+2)

theorem close_lemmas {p : List Formula} {ls F b} (s : ContextProof ls) (cap : ∀a∈p,formulaWeight a≤F)
    (goalSmall : formulaWeight b≤F) (members : ∀l∈ls,l.conclusion∈p)
    (t : DLDS.NaturalDeduction.Tree) (tail : Checked (premises p ls) (cutWeight p.length F) t b) :
    ∃u, Checked [] (cutWeight p.length F) u b ∧ u.nodeCount≤t.nodeCount+ls.length*(lineBudget p.length+2) := by
  induction s generalizing t with
  | nil => exact ⟨_,tail,by simp⟩
  | @snoc xs l first rule ih =>
    have prior : ∀a∈xs,a.conclusion∈p := fun a ha => members a (List.mem_append_left _ ha)
    have head := members l (List.mem_append_right _ List.mem_cons_self)
    obtain ⟨v,body,count⟩ := context_lemma cap prior head rule
    have ctx : premises p (xs++[l])=lemmaFormula p l::premises p xs := by simp [premises]
    rw [ctx] at tail
    have w := lemma_weight p l cap head
    have q : formulaWeight b≤formulaBudget p.length F := goalSmall.trans (Nat.le_add_right ..)
    have wt : formulaWeight (lemmaFormula p l >> b)≤cutWeight p.length F := by
      change 1+formulaWeight (lemmaFormula p l)+formulaWeight b≤1+2*formulaBudget p.length F;omega
    obtain ⟨u,done,total⟩ := ih prior _ ((tail.intro wt).elim body)
    refine ⟨u,done,?_⟩
    simp only [DLDS.NaturalDeduction.Tree.nodeCount] at total
    simp only [List.length_append,List.length_cons,List.length_nil,Nat.zero_add,Nat.add_mul,one_mul]
    omega

theorem context_tree {ls : List Line} {b k F} (s : ContextProof ls) (goal : (⟨[],b,k⟩ : Line)∈ls)
    (weights : ∀l∈ls,formulaWeight l.conclusion≤F) :
    ∃ t, ClosedProof t b ∧ t.nodeCount≤scriptNodes ls.length ∧ weightsFit (cutWeight ls.length F) t := by
  let p := ls.map Line.conclusion
  have len : p.length=ls.length := by simp [p]
  have mem (v : Line) (h : v∈ls) : v.conclusion∈p := List.mem_map.mpr ⟨v,h,rfl⟩
  have cap : ∀f∈p,formulaWeight f≤F := by
    intro f hf;obtain ⟨v,h,rfl⟩ := List.mem_map.mp hf;exact weights v h
  have pin : b∈premises p ls := by
    have : lemmaFormula p ⟨[],b,k⟩∈ls.reverse.map (lemmaFormula p) := List.mem_map.mpr ⟨(⟨[],b,k⟩ : Line),List.mem_reverse.mpr goal,rfl⟩
    simpa [premises,lemmaFormula,needed,DLDS.NonHamiltonicity.HamiltonianContext.Positional.chain] using
      (show lemmaFormula p ⟨[],b,k⟩∈ls.reverse.map (lemmaFormula p) from this)
  have low : F≤cutWeight p.length F := by unfold cutWeight formulaBudget;omega
  obtain ⟨t,ok,size⟩ := close_lemmas s cap (weights _ goal) mem (.hyp b) (.hyp ⟨pin,(weights _ goal).trans low⟩)
  refine ⟨t,⟨ok.formed,?_,ok.conclusion⟩,?_,?_⟩
  · exact List.eq_nil_iff_forall_not_mem.mpr (fun a ha => List.not_mem_nil (ok.uses a ha))
  · simpa [scriptNodes,len,DLDS.NaturalDeduction.Tree.nodeCount] using size
  · simpa [len] using ok.weights


end DLDS.NonHamiltonicity.GraphProof.WitnessSize
