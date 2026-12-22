import DLDS.Flow.Certificate.ContextCertificate.TreeContexts
import DLDS.Compression.LabelContext.Compression

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.Size.CrossCertificate
namespace DLDS.Size.LabelContext

def labelsAt (d : Graph) (v : Vertex) : Finset (List Formula) :=
  ((_root_.DLDS.Compression.MixedEliminationContraction.outgoing d v).map Deduction.DEPENDENCY).toFinset

def targetsAt (d : Graph) (v : Vertex) : Finset Vertex :=
  ((_root_.DLDS.Compression.MixedEliminationContraction.outgoing d v).map Deduction.END).toFinset

theorem labels_bounded {t d} (ok : Supported t d) (v : Vertex) :
    (labelsAt d v).card ≤ _root_.DLDS.Size.contextWidth t + 1 := by
  classical
  let labels := labelsAt d v
  let nonemptyLabels := labels.erase []
  have witness {a} (ha : a ∈ nonemptyLabels) : ∃ p : Ports t,
      depth t p = v.LEVEL ∧ (treeSpec t).formula p = v.FORMULA ∧ DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.context t p = a := by
    obtain ⟨ne,mem⟩ := Finset.mem_erase.mp ha
    obtain ⟨e,he,eq⟩ := List.mem_map.mp (List.mem_toFinset.mp mem)
    obtain ⟨inside,start⟩ := List.mem_filter.mp he
    have hs : e.START = v := by simpa using start
    have orig := ok e inside
    rcases orig with empty | ⟨p,l,f,c⟩
    · exact (ne (eq.symm.trans empty)).elim
    · refine ⟨p,?_,?_,c.trans eq⟩
      · simpa only [placement_depth,zero_add,hs] using l
      · simpa only [placement_formula,hs] using f
  have bound : nonemptyLabels.card ≤ _root_.DLDS.Size.contextWidth t := by
    rcases nonemptyLabels.eq_empty_or_nonempty with hh | ⟨sample,hs⟩
    · simp [hh]
    obtain ⟨p,hp,fp,_⟩ := witness hs
    apply Nat.le_trans _ (DLDS.Size.ContextCertificate.occurrence_width t p)
    rw [hp,fp]
    apply Finset.card_le_card_of_injOn List.toFinset
    · intro a ha
      obtain ⟨q,hq,fq,eq⟩ := witness ha
      rw [← hq,← fq,← eq]
      exact context_in_formula_layer t q
    · intro a ha b hb same
      obtain ⟨p,_,_,rfl⟩ := witness ha
      obtain ⟨q,_,_,rfl⟩ := witness hb
      apply (DLDS.NonHamiltonicity.NonHamiltonicity.TreeQuotient.context_set_eq t p q).mp
      apply (depSetEq_eq_true_iff _ _).mpr
      intro f
      simpa only [List.mem_toFinset] using Finset.ext_iff.mp same f
  have sub : labels ⊆ insert [] nonemptyLabels := by
    intro a ha
    by_cases h : a = [] <;> simp_all [nonemptyLabels]
  exact (Finset.card_le_card sub).trans ((Finset.card_insert_le _ _).trans (Nat.add_le_add_right bound 1))


end DLDS.Size.LabelContext
