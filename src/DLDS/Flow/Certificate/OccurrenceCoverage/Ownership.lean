import DLDS.Flow.Certificate.CertificatePlacement.LocalSupport
import DLDS.Flow.OccurrenceCover.VertexPlacement

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.Flow.ProductionFlow
open DLDS.Flow.Certificate DLDS.Size.CrossCertificate DLDS.Flow.CertificatePlacement
namespace DLDS.Flow.OccurrenceCoverage


theorem initial_owner (t : DLDS.NaturalDeduction.Tree) (p : Ports t) :
    owner t (DLDS.Compression.initial t) p = placement t 0 1 p :=
  DLDS.Flow.AuthorizedPlacement.locate_owner _ (DLDS.Flow.AuthorizedPlacement.tree_unique t 0 1) _ _
    (input_listed t p) (Or.inl rfl)


end DLDS.Flow.OccurrenceCoverage

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.ProductionFlow DLDS.Compression.HorizontalCompressionInput
open DLDS.Flow.Certificate DLDS.Size.CrossCertificate DLDS.Flow.CertificatePlacement DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow.AuthorizedPlacement
namespace DLDS.Flow.OccurrenceCoverage

structure Ownership (t : DLDS.NaturalDeduction.Tree) (g : Graph) : Prop where
  unique : UniqueOwners g.NODES
  assigned : ∀ p : Ports t, ∃ v ∈ g.NODES, Owns v (placement t 0 1 p).NUMBER ∧
    v.LEVEL=depth t p ∧ v.FORMULA=(treeSpec t).formula p

theorem initial_ownership (t : DLDS.NaturalDeduction.Tree) : Ownership t (DLDS.Compression.initial t).graph := by
  refine ⟨tree_unique t 0 1,fun p => ⟨_,input_listed t p,Or.inl rfl,?_,placement_formula _ _ _ _⟩⟩
  simp [placement_depth]

theorem owner_fields {t : DLDS.NaturalDeduction.Tree} {s : State} (h : Ownership t s.graph) (p : Ports t) :
    owner t s p ∈ s.graph.NODES ∧ Owns (owner t s p) (placement t 0 1 p).NUMBER ∧
      (owner t s p).LEVEL=depth t p ∧ (owner t s p).FORMULA=(treeSpec t).formula p := by
  obtain ⟨v,hv,owns,k⟩ := h.assigned p
  rw [owner,locate_owner _ h.unique _ v hv owns]
  exact ⟨hv,owns,k⟩

structure MergedNodes (before after : Graph) (u v z : Vertex) : Prop where
  nodes : after.NODES=((before.NODES.filter fun x => x != v).map fun x => if x==u then z else x)
  numbers : ∀ n, Owns z n ↔ Owns u n ∨ Owns v n
  level : z.LEVEL=u.LEVEL
  formula : z.FORMULA=u.FORMULA

section
variable {g g' : Graph} {u v z : Vertex} (hs : MergedNodes g g' u v z)
include hs
local notation "μ" => _root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint u v z

theorem image_list (hu : u∈g.NODES) (diff : u≠v) (y : Vertex) :
    y∈g'.NODES ↔ ∃ x∈g.NODES, μ x=y := by
  rw [hs.nodes]
  constructor
  · intro h
    obtain ⟨x,m,rfl⟩ := List.mem_map.mp h
    obtain ⟨mem,ne⟩ := List.mem_filter.mp m
    exact ⟨x,mem,by simp [_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,bne_iff_ne.mp ne]⟩
  · rintro ⟨x,hx,rfl⟩
    by_cases xv : x=v
    · subst x
      exact List.mem_map.mpr ⟨u,List.mem_filter.mpr ⟨hu,bne_iff_ne.mpr diff⟩,by simp [_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint]⟩
    · exact List.mem_map.mpr ⟨x,List.mem_filter.mpr ⟨hx,bne_iff_ne.mpr xv⟩,by simp [_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,xv]⟩

theorem owns_image (x : Vertex) (n : Nat) (own : Owns x n) : Owns (μ x) n := by
  by_cases a : x=u
  · subst x;simpa [_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint] using (hs.numbers n).mpr (Or.inl own)
  by_cases b : x=v
  · subst x;simpa [_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint] using (hs.numbers n).mpr (Or.inr own)
  simpa [_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,a,b] using own

theorem image_origin (hu : u ∈ g.NODES) (hv : v ∈ g.NODES) (x : Vertex) (hx : x∈g.NODES)
    (n : Nat) (owns : Owns (μ x) n) : ∃ a∈g.NODES, Owns a n ∧ μ a=μ x := by
  by_cases sel : x=u ∨ x=v
  · have hz : μ x=z := by rcases sel with rfl|rfl <;> simp [_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint]
    rw [hz] at owns ⊢
    rcases (hs.numbers n).mp owns with o|o
    · exact ⟨u,hu,o,by simp [_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint]⟩
    · exact ⟨v,hv,o,by simp [_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint]⟩
  · exact ⟨x,hx,by simpa [_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,(not_or.mp sel).1,(not_or.mp sel).2] using owns,rfl⟩

theorem image_ownership (t : DLDS.NaturalDeduction.Tree) (before : Ownership t g) (hu : u∈g.NODES) (hv : v∈g.NODES)
    (diff : u≠v) (level : u.LEVEL=v.LEVEL) (formula : u.FORMULA=v.FORMULA) : Ownership t g' := by
  constructor
  · intro a ha b hb n oa ob
    obtain ⟨x,hx,rfl⟩ := (image_list hs hu diff a).mp ha
    obtain ⟨y,hy,rfl⟩ := (image_list hs hu diff b).mp hb
    obtain ⟨f,hf,of',ef⟩ := image_origin hs hu hv x hx n oa
    obtain ⟨j,hj,oj,ej⟩ := image_origin hs hu hv y hy n ob
    exact ef.symm.trans ((congrArg μ (before.unique f hf j hj n of' oj)).trans ej)
  · intro p
    obtain ⟨x,hx,ox,lv,ff⟩ := before.assigned p
    refine ⟨μ x,(image_list hs hu diff _).mpr ⟨x,hx,rfl⟩,owns_image hs _ _ ox,?_,?_⟩
    · by_cases a : x=u <;> by_cases b : x=v <;> simp_all [_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,hs.level]
    · by_cases a : x=u <;> by_cases b : x=v <;> simp_all [_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,hs.formula]


end

theorem deduction_nodes_model (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) :
    MergedNodes s.graph (DLDS.Compression.Ancestry.deduction s u v p).graph u v (DLDS.Compression.Contraction.replacement u v) := by
  exact ⟨rfl,fun n => by simp [Owns,DLDS.Compression.Contraction.replacement,List.mem_append,or_assoc,or_comm,or_left_comm,eq_comm],rfl,rfl⟩

theorem fan_nodes_model (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan) :
    MergedNodes s.graph (DLDS.Compression.Fan.applyPlan s u v p).graph u v (DLDS.Compression.Contraction.replacement u v) := by
  exact ⟨rfl,fun n => by simp [Owns,DLDS.Compression.Contraction.replacement,List.mem_append,or_assoc,or_comm,or_left_comm,eq_comm],rfl,rfl⟩

theorem mde_nodes_model (s : State) (u v : Vertex) (l r : Deduction) :
    MergedNodes s.graph (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)).graph u v (DLDS.Compression.MixedEliminationContraction.replacement u v) := by
  exact ⟨rfl,fun n => by simp [Owns,DLDS.Compression.MixedEliminationContraction.replacement,List.mem_append,or_assoc,or_comm,or_left_comm,eq_comm],rfl,rfl⟩
end DLDS.Flow.OccurrenceCoverage

end
