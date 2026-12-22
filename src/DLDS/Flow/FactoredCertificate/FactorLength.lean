import DLDS.Flow.FactoredCertificate.Encoding
import Mathlib.Data.List.Perm.Subperm
import Mathlib.Algebra.Order.BigOperators.Group.List

namespace DLDS.Flow.FactoredCertificate
open Routes DLDS.Encoding.BitCost DLDS.Size.CheckerCost

private def dependencyCharge (d : Dep) := dependencyBits d + 2
private def wordCharge (p : ColourPath) := wordBits p + 2
private def blockCharge (b : Block) := 4 + (b.dependencies.map dependencyCharge).sum + (b.paths.map wordCharge).sum
private def routeCharge (q : Route) := 4 + dependencyCharge q.1 + wordCharge q.2

private theorem list_cost (xs : List α) (w : α → Nat) :
    Cost.list w xs ≤ 1 + (xs.map (fun a => w a + 2)).sum := by
  have h : xs.length.size ≤ xs.length := Nat.size_le.mpr Nat.lt_two_pow_self
  have eq : (xs.map (fun a => w a+2)).sum = (xs.map w).sum + 2*xs.length := by
    clear h
    induction xs with
    | nil => simp
    | cons x xs ih => simp only [List.map_cons,List.sum_cons,List.length_cons]; omega
  simp only [Cost.list,Cost.numeral]; omega

private theorem row_cost (r : Row) :
    Cost.list blockBits r ≤ 1 + (r.map blockCharge).sum := by
  apply (list_cost r _).trans
  apply Nat.add_le_add_left
  induction r with
  | nil => simp
  | cons b bs ih =>
    have hd := list_cost b.dependencies dependencyBits
    have hp := list_cost b.paths wordBits
    change Cost.list dependencyBits b.dependencies ≤ 1+(b.dependencies.map dependencyCharge).sum at hd
    change Cost.list wordBits b.paths ≤ 1+(b.paths.map wordCharge).sum at hp
    simp only [List.map_cons,List.sum_cons,blockCharge,blockBits] at *
    omega

private theorem insert_mass (d : Dep) (ps : List ColourPath) (r : Row) :
    ((insertFibre d ps r).map blockCharge).sum ≤ 4 + dependencyCharge d + (ps.map wordCharge).sum + (r.map blockCharge).sum := by
  induction r with
  | nil => simp [insertFibre,blockCharge]
  | cons b bs ih =>
    by_cases eq : b.paths=ps <;> simp [insertFibre,eq,blockCharge] at ih ⊢ <;> omega

private def fibrePairs (r : List Route) (ds : List Dep) :=
  ds.flatMap fun d => (fibre r d).map (Prod.mk d)

private theorem pairs_member {r : List Route} {ds : List Dep} (q : Route) :
    q ∈ fibrePairs r ds ↔ q.1 ∈ ds ∧ q ∈ r := by
  obtain ⟨d,p⟩ := q
  simp [fibrePairs,List.mem_flatMap,List.mem_map,Prod.mk.injEq]

private theorem pairs_nodup (r : List Route) {ds : List Dep} (nd : ds.Nodup) :
    (fibrePairs r ds).Nodup := by
  induction ds with
  | nil => simp [fibrePairs]
  | cons d ds ih =>
    have h := List.nodup_cons.mp nd
    change (((fibre r d).map (Prod.mk d)) ++ fibrePairs r ds).Nodup
    refine List.nodup_append.mpr ⟨?_,ih h.2,?_⟩
    · have ndp : (fibre r d).Nodup := Finset.sort_nodup _ _
      exact ndp.map (fun a b eq => congrArg Prod.snd eq)
    · intro q left other right eq
      subst other
      obtain ⟨p,_,rfl⟩ := List.mem_map.mp left
      exact h.1 ((pairs_member (r:=r) (ds:=ds) (d,p)).mp right).1

private theorem fibre_charge (d : Dep) (p : ColourPath) (ps : List ColourPath) :
    4 + dependencyCharge d + ((p::ps).map wordCharge).sum ≤ ((p::ps).map (fun x => routeCharge (d,x))).sum := by
  have extra : (ps.map wordCharge).sum ≤ (ps.map (fun x => routeCharge (d,x))).sum := by
    induction ps with
    | nil => simp
    | cons x xs ih => simp only [List.map_cons,List.sum_cons,routeCharge] at ih ⊢; omega
  simp only [List.map_cons,List.sum_cons,routeCharge] at *; omega

private theorem group_mass (r : List Route) (ds : List Dep) (mem : ds ⊆ r.map Prod.fst) :
    ((groupFibres r ds).map blockCharge).sum ≤ ((fibrePairs r ds).map routeCharge).sum := by
  induction ds with
  | nil => simp [groupFibres,fibrePairs]
  | cons d ds ih =>
    have tail := ih (fun {_} hx => mem (List.mem_cons_of_mem d hx))
    have present : ∃ p, (d,p) ∈ r := by
      obtain ⟨⟨z,p⟩,hm,eq⟩ := List.mem_map.mp (mem List.mem_cons_self)
      exact ⟨p, (show z = d from eq) ▸ hm⟩
    obtain ⟨p,hm⟩ := present
    have live := (mem_fibre r d p).mpr hm
    have head : 4+dependencyCharge d+((fibre r d).map wordCharge).sum ≤ ((fibre r d).map (fun x => routeCharge (d,x))).sum := by
      cases eq : fibre r d with
      | nil => simp [eq] at live
      | cons x xs => exact fibre_charge _ _ _
    have step := insert_mass d (fibre r d) (groupFibres r ds)
    change ((insertFibre d (fibre r d) (groupFibres r ds)).map blockCharge).sum ≤
      ((((fibre r d).map (Prod.mk d)) ++ fibrePairs r ds).map routeCharge).sum
    simp only [List.map_append,List.sum_append,List.map_map,Function.comp_def]
    omega

private theorem factored_row_size (r : List Route) :
    Cost.list blockBits (factorRow r) ≤ 5 * Cost.list Cost.route r := by
  cases r with
  | nil => decide
  | cons x xs =>
    let r := x :: xs
    let ds := (r.map Prod.fst).dedup
    have inc : fibrePairs r ds ⊆ r := fun {q} h => ((pairs_member q).mp h).2
    have nd := pairs_nodup r (ds:=ds) (List.nodup_dedup _)
    obtain ⟨ys,perm,sub⟩ := List.subperm_iff.mp (List.subperm_of_subset nd inc)
    have charged : ((fibrePairs r ds).map routeCharge).sum ≤ (r.map routeCharge).sum := by
      rw [← (perm.map routeCharge).sum_eq]
      exact (sub.map routeCharge).sum_le_sum (by intros; omega)
    have each : ∀ q : Route, routeCharge q ≤ 5*Cost.route q := by
      intro q
      simp only [routeCharge,dependencyCharge,wordCharge,dependencyBits,wordBits,Cost.route,Cost.list,Cost.numeral]; omega
    have total (qs : List Route) : (qs.map routeCharge).sum ≤ 5*(qs.map Cost.route).sum := by
      induction qs with
      | nil => simp
      | cons q qs ih => have := each q; simp only [List.map_cons,List.sum_cons]; omega
    have massBound := group_mass r ds (by intro d h; exact List.mem_dedup.mp h)
    have hdr : 1 ≤ Cost.numeral r.length := by unfold Cost.numeral; omega
    change Cost.list blockBits (groupFibres r ds) ≤ 5*Cost.list Cost.route r
    have storage := row_cost (groupFibres r ds)
    have tr := total r
    unfold Cost.list at storage ⊢; omega

/-- Factoring increases the exact encoded bit length by at most a factor of five. -/
theorem factor_encoded_length (c : Certificate) :
    encodedLength (factor c) ≤ 5 * (certificate.encode c).length := by
  rw [stored_length,certificate_length]
  rcases c with ⟨g,rs⟩
  simp only [factor,Cost.certificate,Cost.list,List.length_map,List.map_map]
  have each (l : List (Vertex × List Route)) :
      (l.map (fun e => keyedRowBits (e.1,factorRow e.2))).sum ≤ 5*(l.map Cost.row).sum := by
    induction l with
    | nil => simp
    | cons e es ih =>
      have h := factored_row_size e.2
      simp only [List.map_cons,List.sum_cons,keyedRowBits,Cost.row] at ih ⊢; omega
  simpa only [Function.comp_def] using
    (show Cost.graph g+(Cost.numeral rs.length+(rs.map (fun e => keyedRowBits (e.1,factorRow e.2))).sum) ≤
      5*(Cost.graph g+(Cost.numeral rs.length+(rs.map Cost.row).sum)) by have := each rs; omega)

end DLDS.Flow.FactoredCertificate
