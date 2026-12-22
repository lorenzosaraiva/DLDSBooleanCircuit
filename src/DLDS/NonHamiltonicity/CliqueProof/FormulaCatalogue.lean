import DLDS.NonHamiltonicity.CliqueProof.Family
import DLDS.NonHamiltonicity.GraphProof.EmptyDistinct

 

namespace DLDS.NonHamiltonicity.GraphProof.CliqueIsolate
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding

/-- All seven shapes of node conclusions in the open case tree. -/
def formulaBlock (n i u j v : Nat) : List Formula :=
  [result,position i u,totality i,choices i (vertices u),position i u >> result,
   position i u >> (position j v >> result),position 1 u >> position (n+1) u]

def bodyCatalogue (n : Nat) : List Formula :=
  let indices := List.range (n+2)
  indices.flatMap fun i => indices.flatMap fun u =>
    indices.flatMap fun j => indices.flatMap fun v => formulaBlock n i u j v

theorem block_in_catalogue {n i u j v : Nat} {f : Formula}
    (hi : i≤n+1) (hu : u≤n+1) (hj : j≤n+1) (hv : v≤n+1)
    (hf : f ∈ formulaBlock n i u j v) : f ∈ bodyCatalogue n := by
  simp only [bodyCatalogue,List.mem_flatMap,List.mem_range]
  exact ⟨i,by omega,u,by omega,j,by omega,v,by omega,hf⟩

theorem flatMap_constant_length {α β : Type} (l : List α) (f : α → List β) (m : Nat)
    (each : ∀ x, (f x).length=m) : (l.flatMap f).length=l.length*m := by
  induction l with
  | nil => simp
  | cons a l ih => simp [each,ih,Nat.succ_mul,Nat.add_comm]

theorem body_catalogue_length (n : Nat) : (bodyCatalogue n).length=7*(n+2)^4 := by
  let ids := List.range (n+2)
  have mul {α : Type} (f : Nat → List α) (m : Nat) (h : ∀ a, (f a).length=m) :
      (ids.flatMap f).length=(n+2)*m := by
    simpa [ids] using flatMap_constant_length ids f m h
  calc
    _ = (n+2)*((n+2)*((n+2)*((n+2)*7))) :=
      mul _ _ (fun _ => mul _ _ (fun _ => mul _ _ (fun _ => mul _ _ (fun _ => rfl))))
    _ = _ := by ring

/-- Node conclusions are drawn from a common list throughout a subtree. -/
def Covered (fs : List Formula) : DLDS.NaturalDeduction.Tree → Prop
  | .hyp f => f ∈ fs
  | .intro a b t => (a >> b) ∈ fs ∧ Covered fs t
  | .elim _ b t u => b ∈ fs ∧ Covered fs t ∧ Covered fs u

theorem covered_formulas {fs : List Formula} (t : DLDS.NaturalDeduction.Tree) (cov : Covered fs t) :
    DLDS.Size.SharingFamily.FormulasIn t fs := by
  induction t with
  | hyp f => intro l n v hv; rcases List.mem_singleton.mp hv with rfl; exact cov
  | intro a b t ih =>
    intro l n v hv
    rcases List.mem_cons.mp hv with rfl | hv
    · exact cov.1
    · exact ih cov.2 _ _ _ hv
  | elim a b t u ht hu =>
    intro l n v hv
    rcases List.mem_cons.mp hv with rfl | hv
    · exact cov.1
    · rcases List.mem_append.mp hv with h₁ | h₂
      · exact ht cov.2.1 _ _ _ h₁
      · exact hu cov.2.2 _ _ _ h₂

theorem covered_dependencies {fs : List Formula} (t : DLDS.NaturalDeduction.Tree) (cov : Covered fs t)
    {f : Formula} (mem : f ∈ t.dependencies) : f ∈ fs := by
  induction t with
  | hyp g => exact (List.mem_singleton.mp mem) ▸ cov
  | intro a b t ih =>
    exact ih cov.2 (List.mem_filter.mp (List.mem_eraseDups.mp mem)).1
  | elim a b t u ht hu =>
    rcases List.mem_append.mp (List.mem_eraseDups.mp mem) with m | m
    · exact ht cov.2.1 m
    · exact hu cov.2.2 m

theorem obstruction_covered (n i u j v : Nat) (hi : i≤n+1) (hu : u≤n+1)
    (hj : j≤n+1) (hv : v≤n+1) : Covered (bodyCatalogue n) (obstruction i u j v) :=
  ⟨block_in_catalogue hj hv hi hu (by simp [formulaBlock]),
   block_in_catalogue hi hu hj hv (by simp [formulaBlock]),
   block_in_catalogue hi hu hj hv (by simp [formulaBlock])⟩

theorem cases_covered (n i count : Nat) (hi : i≤n+1) (hc : count≤n+1)
    (a : DLDS.NaturalDeduction.Tree) (b : Nat → DLDS.NaturalDeduction.Tree) (major : Covered (bodyCatalogue n) a)
    (branches : ∀ v ∈ vertices count, Covered (bodyCatalogue n) (b v)) :
    Covered (bodyCatalogue n) (applyCases i (vertices count) a b) := by
  induction count generalizing a with
  | zero => exact ⟨block_in_catalogue hi hc hi hc (by simp [formulaBlock]),major,
      block_in_catalogue hi hc hi hc (by simp [formulaBlock])⟩
  | succ c ih =>
    apply ih (by omega) _ _ (fun v m => branches v (List.mem_cons_of_mem _ m))
    exact ⟨block_in_catalogue hi (show c≤n+1 by omega) hi hc (by simp [formulaBlock]),
      major,branches (c+1) List.mem_cons_self⟩

theorem case_tree_covered (n i : Nat) (hi : i≤n+1) (b : Nat → DLDS.NaturalDeduction.Tree)
    (branches : ∀ v ∈ vertices n, Covered (bodyCatalogue n) (b v)) :
    Covered (bodyCatalogue n) (caseTree i (vertices n) b) :=
  cases_covered n i n hi (by omega) _ _ (block_in_catalogue hi (Nat.le_succ n) hi hi
    (by simp [formulaBlock])) branches

theorem closing_covered (n u v : Nat) (hu : u≤n+1) (hv : v≤n+1) :
    Covered (bodyCatalogue n) (PathGraph.closing n u v) := by
  have hn := Nat.le_succ n
  have one : 1≤n+1 := by omega
  exact ⟨block_in_catalogue hn hv hn hv (by simp [formulaBlock]),
    block_in_catalogue hn hv hn hv (by simp [formulaBlock]),
    obstruction_covered n n v (n+1) u hn hv (by omega) hu,
    block_in_catalogue (Nat.le_refl (n+1)) hu hn hv (by simp [formulaBlock]),
    block_in_catalogue one hu hn hv (by simp [formulaBlock]),
    block_in_catalogue one hu hn hv (by simp [formulaBlock])⟩

theorem branch_covered (n fuel : Nat) (preceding : List Nat) (current : Nat)
    (dimension : preceding.length+fuel+1=n) (bounded : ∀ v ∈ preceding, v≤n)
    (hc : current≤n) : Covered (bodyCatalogue n) (branch n fuel preceding current) := by
  induction fuel generalizing preceding current with
  | zero =>
    apply closing_covered
    · cases preceding with
      | nil => simpa using hc.trans (Nat.le_succ n)
      | cons a l => exact (bounded a List.mem_cons_self).trans (Nat.le_succ n)
    · omega
  | succ fuel ih =>
    refine ⟨block_in_catalogue (show preceding.length+1≤n+1 by omega)
      (hc.trans (Nat.le_succ n)) (hc.trans (Nat.le_succ n)) (hc.trans (Nat.le_succ n)) (by simp [formulaBlock]),?_⟩
    apply case_tree_covered _ _ (by omega)
    intro v hv
    have vb := ((vertices_member n v).mp hv).2
    split_ifs with prior edge
    · have idx := List.idxOf_le_length (a:=v) (l:=preceding++[current])
      simp only [List.length_append,List.length_singleton] at idx
      exact obstruction_covered _ _ _ _ _ (by omega) (by omega) (by omega) (by omega)
    · exact ih (preceding++[current]) v (by simp; omega)
        (by intro x m; rcases List.mem_append.mp m with h | h; exact bounded x h
            exact (List.mem_singleton.mp h) ▸ hc) vb
    · exact obstruction_covered _ _ _ _ _ (by omega) (by omega) (by omega) (by omega)

theorem body_covered (n : Nat) (positive : 1≤n) : Covered (bodyCatalogue n) (body n) :=
  case_tree_covered n 1 (by omega) _ (fun v m =>
    branch_covered n (n-1) [] v (by simp; omega) (by simp) ((vertices_member n v).mp m).2)

theorem body_dependency_bound (n : Nat) (positive : 1≤n) :
    (body n).dependencies.length ≤ 7*(n+2)^4 := by
  have incl : (body n).dependencies.toFinset ⊆ (bodyCatalogue n).toFinset := by
    intro f mem
    exact List.mem_toFinset.mpr (covered_dependencies _ (body_covered n positive) (List.mem_toFinset.mp mem))
  have bound := (Finset.card_le_card incl).trans (List.toFinset_card_le _)
  simpa only [List.toFinset_card_of_nodup (DLDS.Flow.AuthorizedGeneratorClosure.dependencies_nodup _),
    body_catalogue_length] using bound

theorem vocabulary_bound (k : Nat) :
    (DLDS.Compression.CoherentQuotient.vocabulary (tree k)).card ≤ 14*(k+3)^4 := by
  let t := body (k+1)
  let fs := bodyCatalogue (k+1)
  have inside := DLDS.Size.SharingFamily.prefix_catalogue t.dependencies fs t
    (covered_formulas _ (body_covered (k+1) (by omega)))
  have sub : DLDS.Compression.CoherentQuotient.vocabulary (tree k) ⊆
      (DLDS.Size.SharingFamily.prefixCatalogue t.dependencies t ++ fs).toFinset := by
    intro f mem
    obtain ⟨v,hv,rfl⟩ := List.mem_map.mp (List.mem_toFinset.mp mem)
    exact List.mem_toFinset.mpr (inside 0 1 v hv)
  have pre (xs : List Formula) : (DLDS.Size.SharingFamily.prefixCatalogue xs t).length=xs.length := by
    induction xs <;> simp_all [DLDS.Size.SharingFamily.prefixCatalogue]
  have size := (Finset.card_le_card sub).trans (List.toFinset_card_le _)
  simp only [List.length_append,pre,fs,body_catalogue_length] at size
  have deps := body_dependency_bound (k+1) (by omega)
  change t.dependencies.length ≤ 7*(k+3)^4 at deps
  change (DLDS.Compression.CoherentQuotient.vocabulary (tree k)).card ≤ t.dependencies.length + 7*(k+3)^4 at size
  omega
end DLDS.NonHamiltonicity.GraphProof.CliqueIsolate
