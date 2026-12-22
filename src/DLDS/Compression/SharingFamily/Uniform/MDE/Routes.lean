import DLDS.Compression.SharingFamily.FamilyStructure.Preservation
import DLDS.Compression.SharingFamily.Uniform.MDE.Words

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open DLDS.Compression.SharingFamily.Preservation (Incidence)
namespace DLDS.Compression.Ancestry.Uniform

def addressRule (d : Graph) (x : Vertex) : Production → Production
  | .hyp _ => .hyp (.plain::addresses d x)
  | .intro a i _ => .intro a i (addresses d x)
  | .elim m n _ => .elim m n (addresses d x)

theorem mde_selected (s : State) (u v x : Vertex) (l r : Deduction)
    (same : u.FORMULA=v.FORMULA) (hu : u∈s.graph.NODES) (different : u≠v)
    (auth : DLDS.Compression.SharingActions.authorized s=true) (q : Production) (selected : Selected s.productionList s.graph x q) :
    let z := mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)
    Selected z.productionList z.graph (mdeLoc u v x) (addressRule z.graph (mdeLoc u v x) (q.map (mdeLoc u v))) := by
  dsimp only
  let z := mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)
  have member : (mdeLoc u v x,addressRule z.graph (mdeLoc u v x) (q.map (mdeLoc u v)))∈z.productionList := by
    apply List.mem_map.mpr
    refine ⟨(x,q),selected.1,?_⟩
    cases q <;> rfl
  have all := DLDS.Compression.SharingFamily.Preservation.mde_authorized s u v l r same hu different auth
  have permit := List.all_eq_true.mp all _ member
  simp only [Bool.and_eq_true] at permit
  exact ⟨member,permit.2⟩

theorem selected_input_listed (s : State) (inc : Incidence s) (x : Vertex) (q : Production)
    (selected : Selected s.productionList s.graph x q) (i : Use Vertex) (hi : i∈q.inputs) : i.port∈s.graph.NODES := by
  have auth := selected.2
  simp only [authorizedB,Bool.and_eq_true] at auth
  have incoming := of_decide_eq_true (List.all_eq_true.mp auth.1.2 i hi)
  exact (inc.attached _ (mem_incoming_mem_edges x s.graph incoming)).1


theorem mde_seed_extension (s : State) (u v x : Vertex) (moved : Graph) :
    (addresses s.graph x).map Seed.word ⊆
    (addresses (mdeState s u v moved).graph (mdeLoc u v x)).map Seed.word := by
  intro w hw
  obtain ⟨a,ha,he,word⟩ := (address_word_iff _ _ _).mp hw
  exact (address_word_iff _ _ _).mpr ⟨_,mde_retained_record s u v moved a ha,by simp [he],word⟩


end DLDS.Compression.Ancestry.Uniform
