import DLDS.NonHamiltonicity.CliqueProof.PermutationLayers
import DLDS.NonHamiltonicity.GraphProof.PathContextCatalogue

 

namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.NonHamiltonicity.HamiltonianContext.Positional
open PathGraph (Within)

theorem cycle_of_order (g : DLDS.NonHamiltonicity.HamiltonianContext.Positional.Graph) (xs : List Nat)
    (size : xs.length=g.n) (unique : xs.Nodup) (bounded : ∀ v∈xs, Within g.n v)
    (walk : xs.IsChain g.edge) (closed : g.edge (xs.getLastD 0) (xs.headD 0)) :
    HasHamiltonianCycle g := by
  have enough := g.atLeastThree
  have nn : xs≠[] := fun eq => by simp [eq] at size; omega
  let atPos := fun i : Nat => if i=g.n+1 then xs.headD 0 else xs[i-1]?.getD 0
  have get (i : Nat) (lo : 1 ≤ i) (hi : i ≤ g.n) : atPos i=xs[i-1]'(by omega) := by
    simp [atPos,show i≠g.n+1 by omega,List.getElem?_eq_getElem (show i-1<xs.length by omega)]
  have first : atPos 1=xs.headD 0 := by
    rw [get 1 (by omega) (by omega)]
    cases xs with
    | nil => contradiction
    | cons a l => rfl
  have last : atPos g.n=xs.getLastD 0 := by
    rw [get g.n (by omega) (by omega)]
    rw [List.getLastD_eq_getLast?]
    rw [List.getLast?_eq_some_getLast nn,List.getLast_eq_getElem]
    simp [size]
  have wrapped : atPos (g.n+1)=xs.headD 0 := by simp [atPos]
  have all : xs.toFinset=(vertices g.n).toFinset := by
    apply Finset.eq_of_subset_of_card_le
    · intro a ha
      exact List.mem_toFinset.mpr ((vertices_member ..).mpr (bounded a (List.mem_toFinset.mp ha)))
    · rw [List.toFinset_card_of_nodup unique,List.toFinset_card_of_nodup (CliqueIsolate.vertices_nodup _),
          vertices_length,size]
  refine ⟨⟨atPos,?_,?_,?_,wrapped.trans first.symm,?_⟩⟩
  · intro i lo hi
    rw [get i lo hi]
    exact bounded _ (List.getElem_mem _)
  · intro i j li hi lj hj eq
    rw [get i li hi,get j lj hj] at eq
    have := unique.getElem_inj_iff.mp eq
    omega
  · intro v lo hi
    have mem : v∈xs.toFinset := all ▸ List.mem_toFinset.mpr ((vertices_member ..).mpr ⟨lo,hi⟩)
    obtain ⟨i,h,e⟩ := List.getElem_of_mem (List.mem_toFinset.mp mem)
    refine ⟨i+1,by omega,by omega,?_⟩
    simpa only [get (i+1) (by omega) (by omega),Nat.add_sub_cancel] using e
  · intro i lo hi
    by_cases eq : i=g.n
    · subst i; simpa only [last,wrapped] using closed
    · rw [get i lo hi,get (i+1) (by omega) (by omega)]
      have step := (List.isChain_iff_getElem.mp walk) (i-1) (by omega)
      simpa [show i-1+1=i by omega] using step
end DLDS.NonHamiltonicity
