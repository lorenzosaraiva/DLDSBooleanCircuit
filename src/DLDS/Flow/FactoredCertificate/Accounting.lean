import DLDS.Flow.FactoredCertificate.Rows

namespace DLDS.Flow.FactoredCertificate
open Routes

theorem insertFibre_entries (d : Dep) (ps : List ColourPath) (r : Row) :
    rowEntries (insertFibre d ps r) ≤ 1 + ps.length + rowEntries r := by
  induction r with
  | nil => simp [insertFibre,rowEntries]
  | cons b bs ih =>
    by_cases h : b.paths = ps <;>
      simp [insertFibre,h,rowEntries] at ih ⊢ <;> omega

private theorem group_entries (r : List Route) (ds : List Dep) (nd : ds.Nodup) :
    rowEntries (groupFibres r ds) ≤ ds.length + ∑ d ∈ ds.toFinset, (fibre r d).length := by
  induction ds with
  | nil => simp [rowEntries,groupFibres]
  | cons d ds ih =>
    obtain ⟨new,old⟩ := List.nodup_cons.mp nd
    have h := insertFibre_entries d (fibre r d) (groupFibres r ds)
    specialize ih old
    simpa only [groupFibres,List.length_cons,List.toFinset_cons,
      Finset.sum_insert (by simpa using new : d ∉ ds.toFinset)] using
      (show rowEntries (insertFibre d (fibre r d) (groupFibres r ds)) ≤
        ds.length + 1 + ((fibre r d).length + ∑ e ∈ ds.toFinset, (fibre r e).length) by omega)

theorem factorRow_entries (r : List Route) : rowEntries (factorRow r) ≤ 2*r.length := by
  have h := group_entries r (r.map Prod.fst).dedup (List.nodup_dedup _)
  have bounded (d : Dep) : (fibre r d).length ≤ (r.toFinset.filter (fun q => q.1 = d)).card := by
    rw [fibre, Finset.length_sort]
    have eq : ((r.filter (fun q => q.1 == d)).map Prod.snd).toFinset =
        (r.toFinset.filter (fun q => q.1 = d)).image Prod.snd := by
      ext p
      simp [List.mem_map,List.mem_filter,Finset.mem_image,Prod.exists]
    rw [eq]
    exact Finset.card_image_le
  have maps : (r.toFinset : Set Route).MapsTo Prod.fst (r.map Prod.fst).dedup.toFinset := by
    intro q hq
    simp only [Finset.mem_coe,List.mem_toFinset,List.mem_dedup,List.mem_map] at *
    exact ⟨_,hq,rfl⟩
  have count := (Finset.sum_le_sum (s := (r.map Prod.fst).dedup.toFinset) (fun d _ => bounded d)).trans_eq
    (Finset.card_eq_sum_card_fiberwise maps).symm
  have hd : (r.map Prod.fst).dedup.length ≤ r.length := by
    simpa using (List.dedup_sublist (r.map Prod.fst)).length_le
  have hr := List.toFinset_card_le r
  by_cases empty : r = []
  · simp [empty,factorRow,rowEntries]
  simp only [factorRow,List.isEmpty_eq_false_iff.mpr empty,Bool.false_eq_true,if_false]
  omega

theorem factor_entries (c : Certificate) : entries (factor c) ≤ 2 * DLDS.Size.routeCount c := by
  rcases c with ⟨g,rs⟩
  simp only [entries,factor,DLDS.Size.routeCount,List.map_map]
  induction rs with
  | nil => simp
  | cons e es ih =>
    simp only [List.map_cons,List.sum_cons,Function.comp_apply] at *
    have := factorRow_entries e.2
    omega

private theorem map_row_lookup (rows : Routes.Rows) (v : Vertex) (q : Route) :
    q ∈ Kernel.lookup (rows.map fun (u,r) => (u, expandRow (factorRow r))) v ↔
      q ∈ Kernel.lookup rows v := by
  induction rows with
  | nil => rfl
  | cons e es ih =>
    rcases e with ⟨u,r⟩
    by_cases h : u = v <;> simp [Kernel.lookup,Routes.Rows.lookup?,h] at ih ⊢ <;> assumption

theorem expand_factor (c : Certificate) (v : Vertex) (q : Route) :
    q ∈ Certificate.row (expand (factor c)) v ↔ q ∈ Certificate.row c v := by
  simpa [expand,factor,List.map_map,Function.comp_def,Certificate.row] using map_row_lookup c.rows v q

private theorem same_group (r : List Route) (ds : List Dep) (ps : List ColourPath)
    (h : ∀ d ∈ ds, fibre r d = ps) :
    groupFibres r ds = if ds.isEmpty then [] else [⟨ds,ps⟩] := by
  induction ds with
  | nil => rfl
  | cons d ds ih =>
    have a := h d (by simp)
    have b := ih (fun x hx => h x (by simp [hx]))
    cases ds <;> simp [groupFibres,a,insertFibre] at b ⊢ <;> simp_all [insertFibre]

theorem factor_product (r : List Route)
    (full : ∀ d ∈ r.map Prod.fst, ∀ p ∈ r.map Prod.snd, (d,p) ∈ r) :
    let ds := (r.map Prod.fst).dedup
    let ps := (r.map Prod.snd).toFinset.sort
    factorRow r = [⟨ds,ps⟩] ∧ rowEntries (factorRow r) = ds.length + ps.length := by
  dsimp only
  by_cases empty : r = []
  · simp [empty,factorRow,rowEntries]
  have inhabited := empty
  have h (d : Dep) (hd : d ∈ (r.map Prod.fst).dedup) :
      fibre r d = (r.map Prod.snd).toFinset.sort := by
    unfold fibre
    congr 1
    ext p
    simp only [List.mem_toFinset,List.mem_map,List.mem_filter,Prod.exists,
      beq_iff_eq,exists_prop]
    constructor
    · rintro ⟨x,y,⟨hm,_⟩,rfl⟩
      exact ⟨x,y,hm,rfl⟩
    · rintro ⟨x,y,hm,rfl⟩
      exact ⟨d,y,⟨full d (List.mem_dedup.mp hd) y (List.mem_map.mpr ⟨_,hm,rfl⟩),rfl⟩,rfl⟩
  have ne : (r.map Prod.fst).dedup ≠ [] := by simpa using inhabited
  have he := same_group r _ _ h
  simp only [List.isEmpty_eq_false_iff.mpr ne, Bool.false_eq_true, if_false] at he
  simp only [factorRow,List.isEmpty_eq_false_iff.mpr inhabited,Bool.false_eq_true,if_false]
  simp [he,rowEntries]
end DLDS.Flow.FactoredCertificate
