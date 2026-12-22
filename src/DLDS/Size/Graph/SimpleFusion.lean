import Mathlib.Data.Finset.Prod
import DLDS.Flow.MixedDomain.FirstGeometry
import DLDS.Flow.Grid.NaturalDeduction.GridDerivations

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Compression.Fusion DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Compression.SimpleFusion

/-- Global full-record injectivity, across all colours and labels. -/
def Simple (d : Graph) : Prop := ∀e∈d.EDGES,∀f∈d.EDGES,
  e.START=f.START → e.END=f.END → e=f
def Attached (d : Graph) : Prop := ∀e∈d.EDGES,e.START∈d.NODES ∧ e.END∈d.NODES

theorem tree_simple (t : DLDS.NaturalDeduction.Tree) : Simple (ndTreeToGraph t) :=
  fun e he f hf same _=>DLDS.Flow.First.tree_outgoing_unique t e f he hf same

theorem edge_set_bound (d : Graph) (simple : Simple d) (attached : Attached d) :
    d.EDGES.toFinset.card≤d.NODES.toFinset.card^2 := by
  classical
  calc
    d.EDGES.toFinset.card≤(d.NODES.toFinset×ˢd.NODES.toFinset).card := by
      apply Finset.card_le_card_of_injOn (fun e : Deduction=>(e.START,e.END))
      · intro e he
        exact Finset.mem_product.mpr ⟨List.mem_toFinset.mpr (attached e (List.mem_toFinset.mp he)).1,
          List.mem_toFinset.mpr (attached e (List.mem_toFinset.mp he)).2⟩
      · intro e he f hf same
        exact simple e (List.mem_toFinset.mp he) f (List.mem_toFinset.mp hf)
          (congrArg Prod.fst same) (congrArg Prod.snd same)
    _=d.NODES.toFinset.card^2 := by simp [pow_two]

theorem edge_list_bound (d : Graph) (simple : Simple d) (attached : Attached d)
    (nodup : d.EDGES.Nodup) : d.EDGES.length≤d.NODES.toFinset.card^2 := by
  simpa only [List.toFinset_card_of_nodup nodup] using edge_set_bound d simple attached

theorem rewrite_nodup (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) :
    (DLDS.Compression.Contraction.rewrite d u v p).EDGES.Nodup := DLDS.Flow.Semantic.List.eraseDups_nodup' _

theorem endpoint_other (u v x : Vertex) (hu : x≠u) (hv : x≠v) : location u v x=x := by
  simp [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,hu,hv]

theorem endpoint_fibre (u v x y : Vertex) (same : location u v x=location u v y) :
    x=y ∨ ((x=u ∨ x=v) ∧ (y=u ∨ y=v)) ∨
      x=DLDS.Compression.Contraction.replacement u v ∨ y=DLDS.Compression.Contraction.replacement u v := by
  by_cases xu:x=u <;> by_cases xv:x=v <;> by_cases yu:y=u <;> by_cases yv:y=v <;>
    simp_all [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint]

theorem retained_injective (d : Graph) (u v : Vertex)
    (fresh : DLDS.Compression.Contraction.replacement u v∉d.NODES)
    (attached : Attached d) (simple : Simple d)
    (nofork : ∀e∈d.EDGES,∀f∈d.EDGES,e.START=f.START → e.END=u → f.END=v → False)
    (e f : Deduction) (he : e∈d.EDGES) (hf : f∈d.EDGES)
    (eu : e.START≠u) (ev : e.START≠v) (fu : f.START≠u) (fv : f.START≠v)
    (hs : location u v e.START=location u v f.START)
    (ht : location u v e.END=location u v f.END) : e=f := by
  rw [endpoint_other u v e.START eu ev,endpoint_other u v f.START fu fv] at hs
  rcases endpoint_fibre u v e.END f.END ht with same|⟨a,b⟩|a|b
  · exact simple e he f hf hs same
  · rcases a with a|a <;> rcases b with b|b
    · exact simple e he f hf hs (a.trans b.symm)
    · exact False.elim (nofork e he f hf hs a b)
    · exact False.elim (nofork f hf e he hs.symm b a)
    · exact simple e he f hf hs (a.trans b.symm)
  · exact False.elim (fresh (a ▸ (attached e he).2))
  · exact False.elim (fresh (b ▸ (attached f hf).2))


end DLDS.Compression.SimpleFusion
