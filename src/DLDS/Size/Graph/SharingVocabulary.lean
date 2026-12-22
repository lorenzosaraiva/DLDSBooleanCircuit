import DLDS.Compression.Input.Sharing

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
open DLDS.Encoding.StoredPayload
namespace DLDS.Size.SharingFamily


def bodyCatalogue : Nat → List Formula
  | 0 => [atom 0]
  | k+1 => atom (k+1) :: (atom k >> atom (k+1)) :: function k :: bodyCatalogue k

def prefixCatalogue : List Formula → DLDS.NaturalDeduction.Tree → List Formula
  | [], _ => []
  | a :: xs, t => (closeOver (a::xs) t).conclusion :: prefixCatalogue xs t

def catalogue (k : Nat) : List Formula := prefixCatalogue (body k).dependencies (body k) ++ bodyCatalogue k

def FormulasIn (t : DLDS.NaturalDeduction.Tree) (xs : List Formula) : Prop :=
  ∀ level next v, v ∈ (encodeNDTreeAt t level next).nodes → v.FORMULA ∈ xs

theorem body_catalogue (k : Nat) : FormulasIn (body k) (bodyCatalogue k) := by
  induction k with
  | zero => intro l n v hv; rcases List.mem_singleton.mp hv with rfl; simp [bodyCatalogue,body,encodeNDTreeAt]
  | succ k ih =>
      intro l n v hv
      simp only [body,encodeNDTreeAt,List.mem_cons,List.mem_append,List.not_mem_nil,or_false] at hv
      rcases hv with rfl | ((rfl | rfl | h) | h)
      · simp [bodyCatalogue]
      · simp [bodyCatalogue]
      · simp [bodyCatalogue]
      · exact List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (ih _ _ _ h)))
      · exact List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (ih _ _ _ h)))

theorem prefix_catalogue (xs fs : List Formula) (t : DLDS.NaturalDeduction.Tree) (bodyIn : FormulasIn t fs) :
    FormulasIn (closeOver xs t) (prefixCatalogue xs t ++ fs) := by
  induction xs with
  | nil => exact bodyIn
  | cons a xs ih =>
      intro l n v hv
      rcases List.mem_cons.mp hv with rfl | hv
      · exact List.mem_cons_self
      · exact List.mem_cons_of_mem _ (ih _ _ v hv)

theorem catalogue_length (k : Nat) : (catalogue k).length = 4*k+2 := by
  have b : (bodyCatalogue k).length = 3*k+1 := by
    induction k with
    | zero => rfl
    | succ k ih => simp only [bodyCatalogue,List.length_cons,ih]; omega
  have p (xs : List Formula) (t : DLDS.NaturalDeduction.Tree) : (prefixCatalogue xs t).length = xs.length := by
    induction xs <;> simp_all [prefixCatalogue]
  simp only [catalogue,List.length_append,p,dependency_length,b]
  omega

theorem vocabulary (k : Nat) :
    ((ndTreeToGraph (tree k)).NODES.map Vertex.FORMULA).toFinset.card ≤ 4*k+2 := by
  have inside := prefix_catalogue (body k).dependencies (bodyCatalogue k) (body k) (body_catalogue k)
  have subset : ((ndTreeToGraph (tree k)).NODES.map Vertex.FORMULA).toFinset ⊆ (catalogue k).toFinset := by
    intro f hf
    obtain ⟨v,hv,rfl⟩ := List.mem_map.mp (List.mem_toFinset.mp hf)
    exact List.mem_toFinset.mpr (inside 0 1 v hv)
  exact (Finset.card_le_card subset).trans ((List.toFinset_card_le _).trans (le_of_eq (catalogue_length k)))

theorem catalogue_weight (k : Nat) (f : Formula) (hf : f ∈ catalogue k) :
    formulaWeight f ≤ (k+1)*(3*k+10)+k+2 := by
  have bodyBound (k : Nat) : ∀ f ∈ bodyCatalogue k, formulaWeight f ≤ 3*k+9 := by
    induction k with
    | zero => intro f hf; rcases List.mem_singleton.mp hf with rfl; rw [atom_weight]; omega
    | succ k ih =>
        intro f hf
        rcases List.mem_cons.mp hf with rfl | hf
        · rw [atom_weight]; omega
        rcases List.mem_cons.mp hf with rfl | hf
        · simp only [formulaWeight,atom_weight]; omega
        rcases List.mem_cons.mp hf with rfl | hf
        · rw [function_weight]; omega
        · exact (ih f hf).trans (by omega)
  have prefixBound (xs : List Formula) (t : DLDS.NaturalDeduction.Tree) : ∀ f ∈ prefixCatalogue xs t,
      formulaWeight f ≤ formulaWeight (closeOver xs t).conclusion := by
    induction xs with
    | nil => simp [prefixCatalogue]
    | cons a xs ih =>
        intro f hf
        rcases List.mem_cons.mp hf with rfl | hf
        · exact Nat.le_refl _
        · exact (ih f hf).trans (by change _ ≤ 1+formulaWeight a+_; omega)
  rcases List.mem_append.mp hf with hp | hb
  · exact (prefixBound _ _ f hp).trans (conclusion_weight k)
  · have h := bodyBound k f hb
    by_cases zero : k=0
    · subst k
      rcases List.mem_singleton.mp hb with rfl
      rw [atom_weight]; omega
    · nlinarith

end DLDS.Size.SharingFamily
