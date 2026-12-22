import DLDS.Compression.Input.TreeEncodingInvariants
import DLDS.Flow.OccurrenceCover.ContractionState

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.AuthorizedZone
namespace DLDS.Flow.AuthorizedPlacement

def Owns (v : Vertex) (number : Nat) : Prop := v.NUMBER = number ∨ number ∈ v.PAST

def UniqueOwners (nodes : List Vertex) : Prop :=
  ∀ u ∈ nodes, ∀ v ∈ nodes, ∀ number, Owns u number → Owns v number → u = v

theorem ownsB (v : Vertex) (number : Nat) :
    (v.NUMBER == number || v.PAST.contains number) = true ↔ Owns v number := by
  simp [Owns,Bool.or_eq_true,beq_iff_eq,List.contains_iff_mem]


theorem tree_unique (t : DLDS.NaturalDeduction.Tree) (level next : Nat) :
    UniqueOwners (DLDS.Compression.HorizontalCompressionInput.encodeNDTreeAt t level next).nodes := by
  intro u hu v hv number ou ov
  have up := DLDS.Compression.HorizontalCompressionInput.encodeNDTreeAt_nodes_past_empty t level next u hu
  have vp := DLDS.Compression.HorizontalCompressionInput.encodeNDTreeAt_nodes_past_empty t level next v hv
  simp only [Owns,up,vp,List.not_mem_nil,or_false] at ou ov
  exact DLDS.Compression.HorizontalCompressionInput.encodeNDTreeAt_number_injective hu hv (ou.trans ov.symm)

theorem find_owner (nodes : List Vertex) (unique : UniqueOwners nodes) (number : Nat)
    (v : Vertex) (listed : v ∈ nodes) (owns : Owns v number) :
    nodes.find? (fun w => w.NUMBER == number || w.PAST.contains number) = some v := by
  induction nodes with
  | nil => contradiction
  | cons first rest ih =>
      by_cases same : Owns first number
      · have eq := unique first (by simp) v listed number same owns
        rw [← eq]
        simp only [List.find?,(ownsB first number).mpr same]
      · have failed : (first.NUMBER == number || first.PAST.contains number) = false := by
          cases h : first.NUMBER == number || first.PAST.contains number
          · rfl
          · exact False.elim (same ((ownsB first number).mp h))
        have tail : v ∈ rest := by
          rcases List.mem_cons.mp listed with rfl | member
          · contradiction
          · exact member
        have restUnique : UniqueOwners rest := by
          intro u hu v hv n ou ov
          exact unique u (by simp [hu]) v (by simp [hv]) n ou ov
        simp only [List.find?,failed,ih restUnique tail]

theorem locate_owner (d : Graph) (unique : UniqueOwners d.NODES) (prior v : Vertex)
    (listed : v ∈ d.NODES) (owns : Owns v prior.NUMBER) : locate d prior = v := by
  simp only [locate,find_owner d.NODES unique prior.NUMBER v listed owns]
  rfl


end DLDS.Flow.AuthorizedPlacement
