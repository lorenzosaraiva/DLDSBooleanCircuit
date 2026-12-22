import DLDS.Compression.Driver.AdaptiveGeometry
import DLDS.Compression.SharingFamily.MDE

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open scoped List
namespace DLDS.Compression.Ancestry.Uniform

def RightFresh (nodes : List Vertex) : Prop :=
  ∀ u v,(u,v)∈DLDS.Compression.Adaptive.pairs nodes → v.COLLAPSED=false

theorem pairs_sublist {xs ys : List Vertex} (sub : xs <+ ys) :
    DLDS.Compression.Adaptive.pairs xs <+ DLDS.Compression.Adaptive.pairs ys := by
  induction sub with
  | slnil => exact List.Sublist.refl _
  | cons a sub ih => exact ih.trans (List.sublist_append_right _ _)
  | cons₂ a sub ih =>
    exact ((sub.filter (fun b=>a != b && a.LEVEL==b.LEVEL && a.FORMULA==b.FORMULA)).map
      (fun b=>(a,b))).append ih

theorem pairs_map_preimage (xs : List Vertex) (f : Vertex → Vertex)
    (levels : ∀x,(f x).LEVEL=x.LEVEL) (formulas : ∀x,(f x).FORMULA=x.FORMULA)
    (u v : Vertex) (member : (u,v)∈DLDS.Compression.Adaptive.pairs (xs.map f)) :
    ∃ x y,(x,y)∈DLDS.Compression.Adaptive.pairs xs ∧ f x=u ∧ f y=v := by
  induction xs generalizing u v with
  | nil => simp [DLDS.Compression.Adaptive.pairs] at member
  | cons x xs ih =>
    simp only [List.map_cons,DLDS.Compression.Adaptive.pairs,List.mem_append] at member
    rcases member with first|tail
    · obtain ⟨z,hz,eq⟩ := List.mem_map.mp first
      obtain ⟨hz,guard⟩ := List.mem_filter.mp hz
      obtain ⟨y,hy,rfl⟩ := List.mem_map.mp hz
      cases eq
      have facts : f x≠f y ∧ x.LEVEL=y.LEVEL ∧ x.FORMULA=y.FORMULA := by
        simpa [Bool.and_eq_true,levels,formulas,and_assoc] using guard
      have different : x≠y := fun eq=>facts.1 (congrArg f eq)
      refine ⟨x,y,?_,rfl,rfl⟩
      simp [DLDS.Compression.Adaptive.pairs,hy,different,facts.2.1,facts.2.2]
    · obtain ⟨a,b,h,ha,hb⟩ := ih u v tail
      exact ⟨a,b,by simp only [DLDS.Compression.Adaptive.pairs,List.mem_append]; exact Or.inr h,ha,hb⟩

/-- Deleting the right occurrence and replacing the first occurrence of a
horizontal class cannot put a collapsed occurrence after a class peer. -/
theorem collapse_right_fresh (nodes : List Vertex) (u v fresh : Vertex) (f : Vertex → Vertex)
    (point : ∀x,f x=if x=u ∨ x=v then fresh else x)
    (levels : ∀x,(f x).LEVEL=x.LEVEL) (formulas : ∀x,(f x).FORMULA=x.FORMULA)
    (before : RightFresh nodes) (first : ∀w,(w,u)∉DLDS.Compression.Adaptive.pairs nodes) :
    RightFresh ((nodes.filter fun a=>a != v).map fun a=>if a==u then fresh else a) := by
  have eq : ((nodes.filter fun a=>a != v).map fun a=>if a==u then fresh else a)=
      (nodes.filter fun a=>a != v).map f := by
    apply List.map_congr_left
    intro x hx
    have ne : x≠v := by simpa using (List.mem_filter.mp hx).2
    simp [point,ne]
  rw [eq]
  intro a b member
  obtain ⟨x,y,pair,ha,hb⟩ := pairs_map_preimage _ f levels formulas a b member
  have facts := DLDS.Compression.Adaptive.pair_sound _ x y pair
  have notV : y≠v := by simpa using (List.mem_filter.mp facts.2.1).2
  have sub : (nodes.filter fun a=>a != v) <+ nodes := List.filter_sublist
  have priorPair := (pairs_sublist sub).subset pair
  have notU : y≠u := by intro eq; subst y; exact first x priorPair
  have fixed : f y=y := by simp [point,notU,notV]
  rw [← hb,fixed]
  exact before x y priorPair

theorem mde_level (u v : Vertex) (same : u.LEVEL=v.LEVEL) (x : Vertex) :
    (mdeLoc u v x).LEVEL=x.LEVEL := by
  by_cases left : x=u <;> by_cases right : x=v <;>
    simp_all [mdeLoc,DLDS.Compression.MixedEliminationContraction.replaceEndpoint,DLDS.Compression.MixedEliminationContraction.replacement]

end DLDS.Compression.Ancestry.Uniform
