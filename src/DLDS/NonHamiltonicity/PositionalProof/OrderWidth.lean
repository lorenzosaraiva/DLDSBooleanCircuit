import DLDS.NonHamiltonicity.GraphProof.ContextLayers
import DLDS.NonHamiltonicity.PositionalProof.PositionContexts

 

namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Size.CrossCertificate DLDS.Size.ContextCertificate
open CliqueIsolate (descent vertices_nodup)
variable (edge : Nat → Nat → Bool)

def pathOrders (vs : List Nat) : Finset (List Nat) :=
  vs.permutations.toFinset.filter fun xs => xs.IsChain (fun u v => edge u v=true)

theorem mem_pathOrders (vs xs : List Nat) : xs ∈ pathOrders edge vs ↔
    xs.Perm vs ∧ xs.IsChain (fun u v => edge u v=true) := by
  simp [pathOrders,List.mem_permutations]

theorem order_injective {n : Nat} {vs xs ys : List Nat} (unique : vs.Nodup)
    (bounds : ∀ v∈vs, v∈vertices n) (small : vs.length<n) (px : xs.Perm vs) (py : ys.Perm vs)
    (eq : orderContext edge n xs=orderContext edge n ys) : xs=ys := by
  have lengthEq := px.length_eq.trans py.length_eq.symm
  have nx := px.nodup_iff.mpr unique
  have ny := py.nodup_iff.mpr unique
  apply List.ext_getElem lengthEq
  intro i hi hj
  have mem := List.getElem_mem hi
  have listed := bounds _ (px.mem_iff.mp mem)
  have m := (tagged_position edge (px.length_eq ▸ small) mem listed (xs.idxOf xs[i]+1)).mpr rfl
  rw [eq,lengthEq] at m
  have same := (tagged_position edge (py.length_eq ▸ small) (py.mem_iff.mpr (px.mem_iff.mp mem)) listed _).mp m
  have ix := List.Nodup.idxOf_getElem nx i hi
  have iy := List.Nodup.idxOf_getElem ny i hj
  have eqIdx : ys.idxOf xs[i]=ys.idxOf ys[i] := by omega
  exact (List.idxOf_inj (py.mem_iff.mpr (px.mem_iff.mp mem))).mp eqIdx

theorem path_order_layer (n : Nat) (vs : List Nat) (unique : vs.Nodup)
    (bounds : ∀ v∈vs, v∈vertices n) (small : vs.length<n) :
    (pathOrders edge vs).card ≤
      (formulaContexts (body edge n) (descent vs) result).card := by
  apply Finset.card_le_card_of_injOn (orderContext edge n)
  · intro xs mem
    obtain ⟨perm,walk⟩ := (mem_pathOrders edge vs xs).mp mem
    have level : descent xs=descent vs := (perm.map _).sum_eq
    have hit := order_layer edge n xs (perm.nodup_iff.mpr unique)
      (fun v hv => (vertices_member _ _).mp (bounds _ (perm.mem_iff.mp hv)))
      (perm.length_eq ▸ small) walk
    rw [layer_contexts]
    exact List.mem_toFinset.mpr (List.mem_map.mpr ⟨_,List.mem_filter.mpr
      ⟨level ▸ hit,by simp [splitAtHistory,caseTree_conclusion]⟩,rfl⟩)
  · intro xs mx ys my eq
    exact order_injective edge unique bounds small ((mem_pathOrders ..).mp mx).1
      ((mem_pathOrders ..).mp my).1 eq

/-- Bounds the number of admissible path orderings by the context width of the positional tree under the stated listing and distinctness hypotheses. -/
theorem path_order_width (n : Nat) (vs : List Nat) (unique : vs.Nodup)
    (bounds : ∀ v∈vs, v∈vertices n) (small : vs.length<n) :
    (pathOrders edge vs).card ≤ _root_.DLDS.Size.contextWidth (tree edge n) := by
  have upper := formula_layer_le_width (tree edge n) ((body edge n).dependencies.length+descent vs) result
  change (formulaContexts (DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding.closeOver _ _) _ result).card ≤ _ at upper
  rw [close_formula_layer] at upper
  exact (path_order_layer edge n vs unique bounds small).trans upper

theorem clique_order_count (k : Nat) :
    (pathOrders (CliqueIsolate.adjacent (k+1)) (vertices k)).card=k.factorial := by
  have all : pathOrders (CliqueIsolate.adjacent (k+1)) (vertices k)=(vertices k).permutations.toFinset := by
    ext xs
    rw [mem_pathOrders,List.mem_toFinset,List.mem_permutations]
    refine and_iff_left_of_imp fun perm => List.isChain_iff_getElem.mpr ?_
    intro i h
    have a := ((vertices_member _ _).mp (perm.mem_iff.mp (List.getElem_mem (show i<xs.length by omega)))).2
    have b := ((vertices_member _ _).mp (perm.mem_iff.mp (List.getElem_mem h))).2
    have uniq := perm.nodup_iff.mpr (vertices_nodup k)
    simp only [CliqueIsolate.adjacent,decide_eq_true_eq]
    exact ⟨by omega,by omega,fun eq => (by omega : i≠i+1) (uniq.getElem_inj_iff.mp eq)⟩
  rw [all,List.toFinset_card_of_nodup (List.nodup_permutations _ (vertices_nodup _)),List.length_permutations,vertices_length]

end DLDS.NonHamiltonicity
