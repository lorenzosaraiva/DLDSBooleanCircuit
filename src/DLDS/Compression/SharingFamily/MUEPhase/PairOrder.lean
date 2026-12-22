import DLDS.Compression.SharingFamily.Uniform.Order
import DLDS.Compression.SharingFamily.Uniform.Selection

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open scoped List
namespace DLDS.Compression.Ancestry.Uniform

theorem pair_vertices_order {xs : List Vertex} {u v : Vertex}
    (member : (u,v)∈DLDS.Compression.Adaptive.pairs xs) : [u,v]<+xs := by
  induction xs with
  | nil => simp [DLDS.Compression.Adaptive.pairs] at member
  | cons x xs ih =>
    rcases List.mem_append.mp member with first|tail
    · obtain ⟨y,hy,eq⟩ := List.mem_map.mp first
      have left : x=u := congrArg Prod.fst eq
      have right : y=v := congrArg Prod.snd eq
      subst u; subst v
      exact (List.singleton_sublist.mpr (List.mem_filter.mp hy).1).cons₂ x
    · exact (ih tail).cons x

theorem pair_of_vertices_order {xs : List Vertex} {u v : Vertex}
    (order : [u,v]<+xs) (different : u≠v)
    (level : u.LEVEL=v.LEVEL) (formula : u.FORMULA=v.FORMULA) :
    (u,v)∈DLDS.Compression.Adaptive.pairs xs := by
  apply (pairs_sublist order).subset
  simp [DLDS.Compression.Adaptive.pairs,different,level,formula]

theorem pair_filter_kept {xs : List Vertex} {u v : Vertex} (keep : Vertex→Bool)
    (member : (u,v)∈DLDS.Compression.Adaptive.pairs xs) (hu : keep u=true) (hv : keep v=true) :
    (u,v)∈DLDS.Compression.Adaptive.pairs (xs.filter keep) := by
  have facts := DLDS.Compression.Adaptive.pair_sound xs u v member
  apply pair_of_vertices_order
    (by simpa [hu,hv] using (pair_vertices_order member).filter keep)
    facts.2.2.1 facts.2.2.2.1 facts.2.2.2.2

theorem pair_map_kept {xs : List Vertex} {u v : Vertex} (f : Vertex→Vertex)
    (member : (u,v)∈DLDS.Compression.Adaptive.pairs xs) (different : f u≠f v)
    (level : ∀x,(f x).LEVEL=x.LEVEL) (formula : ∀x,(f x).FORMULA=x.FORMULA) :
    (f u,f v)∈DLDS.Compression.Adaptive.pairs (xs.map f) := by
  have facts := DLDS.Compression.Adaptive.pair_sound xs u v member
  exact pair_of_vertices_order (by simpa using (pair_vertices_order member).map f)
    different (by simpa only [level] using facts.2.2.2.1)
    (by simpa only [formula] using facts.2.2.2.2)

 
theorem earlier_location_survives {xs : List Vertex} {u v x w : Vertex}
    (nodup : xs.Nodup) (selected : (u,v)∈DLDS.Compression.Adaptive.pairs xs)
    (earlier : (w,x)∈DLDS.Compression.Adaptive.pairs xs) (xu : x≠u) (xv : x≠v)
    (fresh : x.COLLAPSED=false) :
    (location u v w,location u v x)∈DLDS.Compression.Adaptive.pairs
      ((xs.filter fun a=>a != v).map (location u v)) := by
  have selectedFacts := DLDS.Compression.Adaptive.pair_sound xs u v selected
  obtain ⟨a,pair,av,aw⟩ : ∃a,(a,x)∈DLDS.Compression.Adaptive.pairs xs ∧ a≠v ∧ location u v a=location u v w := by
    by_cases eq : w=v
    · subst w
      have chain := (pair_chain_order xs nodup u v x selected earlier).2
      exact ⟨u,chain.subset (by simp),selectedFacts.2.2.1,by simp [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint]⟩
    · exact ⟨w,earlier,eq,rfl⟩
  have fx : location u v x=x := by simp [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,xu,xv]
  have ne : location u v a≠location u v x := by
    rw [fx]
    by_cases au : a=u
    · subst a
      intro eq
      have flag := congrArg Vertex.COLLAPSED eq
      simp [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,DLDS.Compression.Contraction.replacement,fresh] at flag
    · simpa [location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,au,av] using
        (DLDS.Compression.Adaptive.pair_sound xs a x pair).2.2.1
  simpa only [aw] using pair_map_kept (location u v)
    (pair_filter_kept (fun a=>a != v) pair (by simpa) (by simpa)) ne
    (DLDS.Compression.Fan.location_level u v selectedFacts.2.2.2.1)
    (location_formula u v selectedFacts.2.2.2.2)


end DLDS.Compression.Ancestry.Uniform
