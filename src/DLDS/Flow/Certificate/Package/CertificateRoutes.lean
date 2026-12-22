import DLDS.Size.Checker.PackageBudget

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Size.CrossCertificate DLDS.Compression.Fusion
open DLDS.Flow.ProductionRows (evaluate)
namespace DLDS.Size.CompactProof


theorem row_dictionary (productionList : _root_.DLDS.Flow.ProductionList) (d : Graph) (dom : _root_.DLDS.Flow.WellFormed d) (fuel : Nat)
    (v : Vertex) (listed : v ∈ d.NODES) :
    (evaluate productionList d fuel v).length ≤ 2^(d.NODES.map Vertex.FORMULA).toFinset.card*(1+DLDS.Flow.FlowSize.wordTotal d) := by
  let rs := (evaluate productionList d fuel v).toFinset
  let fs := (d.NODES.map Vertex.FORMULA).toFinset
  let code := fun r : _root_.DLDS.Flow.Routes.Route => (r.1.toFinset,r.2)
  let target := fs.powerset ×ˢ (DLDS.Flow.FlowSize.residuals d).toFinset
  have maps : Set.MapsTo code (rs : Set _root_.DLDS.Flow.Routes.Route) (target : Set _) := by
    intro r hr
    obtain ⟨_,dep,word⟩ := route_fields productionList d dom fuel v listed r (List.mem_toFinset.mp hr)
    exact Finset.mem_product.mpr ⟨Finset.mem_powerset.mpr (fun _ hf => List.mem_toFinset.mpr (dep (List.mem_toFinset.mp hf))),
      List.mem_toFinset.mpr (DLDS.Flow.FlowSize.residual_member d r.2 word)⟩
  have inj : (rs : Set _root_.DLDS.Flow.Routes.Route).InjOn code := by
    intro a ha b hb eq
    apply DLDS.Size.AuthorizedRouteBounds.route_eq_of_same_set_word productionList d fuel v a b ha hb
    · apply (depSetEq_eq_true_iff ..).mpr
      intro f
      have sets : a.1.toFinset=b.1.toFinset := congrArg Prod.fst eq
      simpa only [List.mem_toFinset] using (show f ∈ a.1.toFinset ↔ f ∈ b.1.toFinset from sets ▸ Iff.rfl)
    · exact congrArg (fun p : Finset Formula × ColourPath => p.2) eq
  have h := Finset.card_le_card_of_injOn code maps inj
  rw [←List.toFinset_card_of_nodup (DLDS.Size.AuthorizedRouteBounds.evaluate_nodup ..)]
  exact h.trans ((Finset.card_product ..).le.trans (by
    rw [Finset.card_powerset]; exact Nat.mul_le_mul_left _ ((List.toFinset_card_le _).trans_eq (DLDS.Flow.FlowSize.residuals_length d))))


end DLDS.Size.CompactProof
