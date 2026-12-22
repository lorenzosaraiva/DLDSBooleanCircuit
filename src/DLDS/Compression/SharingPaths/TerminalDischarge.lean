import DLDS.Flow.Validity.ProductionRoutes

 

namespace DLDS.Size.SharingFamily
open DLDS.Flow DLDS.Flow.Routes DLDS.Compression
open DLDS.Compression.SharingFamily.Prefix

/-- In the completed sharing graph even the additional full-table words exhaust at its terminal vertex. -/
theorem productions_root_word (k : Nat) (fuel : Nat) (r : Route)
    (mem : r ∈ _root_.DLDS.Compression.Output.evaluate (productions (Output.execute k).state.graph) (Output.execute k).state.graph fuel (originalRoot k)) :
    r.2 = [] := by
  let s := (Output.execute k).state
  have frame := Output.execute_frame k
  have words : ProductionRows.WordFrame (productions s.graph) := by
    intro x q entry seed member
    exact selected_seed_fit (Ancestry.realized_fit frame.levels frame.realized)
      ⟨entry,productions_authorized _ _ _ entry⟩ seed member
  exact ProductionRows.level_zero_exhausts _ _ frame.levels words _ (root_level k) _ _ mem

/-- Strict full-table validity for the sharing output reduces exactly to dependency discharge at its unique root. -/
theorem valid_iff_root_dependencies (k : Nat) :
    let g := (Output.execute k).state.graph
    Valid g ↔ ∀ r ∈ _root_.DLDS.Compression.Output.evaluate (productions g) g (stdFuel g) (originalRoot k), r.1 = [] := by
  let s := (Output.execute k).state
  have frame := Output.execute_frame k
  have checked := Output.package_checked k
  rw [Output.package_identity] at checked
  have original : _root_.DLDS.Flow.ValidWith s.productionList s.graph := Certificate.formation_valid _ _ _ ((Certificate.check_iff ..).mp checked)
  change Valid s.graph ↔ _
  rw [valid_iff_full_roots_closed original]
  constructor
  · exact fun h r hr => (h _ frame.root.1 (List.isEmpty_iff.mpr frame.root.2) r hr).1
  · intro h x hx ht r hr
    obtain rfl := frame.terminal x hx (List.isEmpty_iff.mp ht)
    exact ⟨h r hr,productions_root_word k _ r hr⟩

end DLDS.Size.SharingFamily
