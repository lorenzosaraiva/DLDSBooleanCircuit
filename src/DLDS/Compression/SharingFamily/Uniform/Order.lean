import DLDS.Compression.SharingFamily.Coherence

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open scoped List
namespace DLDS.Compression.Ancestry.Uniform

theorem pairs_nodup (xs : List Vertex) (nodup : xs.Nodup) : (DLDS.Compression.Adaptive.pairs xs).Nodup := by
  induction xs with
  | nil => simp [DLDS.Compression.Adaptive.pairs]
  | cons x xs ih =>
    have nd := List.nodup_cons.mp nodup
    rw [DLDS.Compression.Adaptive.pairs,List.nodup_append]
    refine ⟨List.Nodup.map (fun a b h=>congrArg Prod.snd h) (nd.2.filter _),ih nd.2,?_⟩
    intro a ha b hb eq
    obtain ⟨y,hy,rfl⟩ := List.mem_map.mp ha
    have first := (DLDS.Compression.Adaptive.pair_sound xs b.1 b.2 hb).1
    have same : x=b.1 := congrArg Prod.fst eq
    exact nd.1 (same ▸ first)

theorem pending_nodup (d : Graph) (phase : Phase) (nodup : d.NODES.Nodup) : (pending phase d).Nodup := by
  exact (List.mergeSort_perm _ _).nodup_iff.mpr ((pairs_nodup d.NODES nodup).filter _)

theorem pair_across_append {α : Type} {xs ys : List α} {a b : α} (ha : a∈xs) (hb : b∈ys) :
    [a,b]<+xs++ys := (List.singleton_sublist.mpr ha).append (List.singleton_sublist.mpr hb)

 
theorem pair_chain_order (xs : List Vertex) (nodup : xs.Nodup) (w u v : Vertex)
    (wu : (w,u)∈DLDS.Compression.Adaptive.pairs xs) (uv : (u,v)∈DLDS.Compression.Adaptive.pairs xs) :
    [(w,u),(u,v)]<+DLDS.Compression.Adaptive.pairs xs ∧ [(w,v),(u,v)]<+DLDS.Compression.Adaptive.pairs xs := by
  induction xs with
  | nil => simp [DLDS.Compression.Adaptive.pairs] at wu
  | cons x xs ih =>
    have nd := List.nodup_cons.mp nodup
    have wuFacts := DLDS.Compression.Adaptive.pair_sound (x::xs) w u wu
    have uvFacts := DLDS.Compression.Adaptive.pair_sound (x::xs) u v uv
    simp only [DLDS.Compression.Adaptive.pairs,List.mem_append] at wu uv
    rcases wu with first|tail
    · obtain ⟨y,hy,eq⟩ := List.mem_map.mp first
      have xw : x=w := congrArg Prod.fst eq
      have yu : y=u := congrArg Prod.snd eq
      have emitWU : (w,u)∈(xs.filter fun a=>x != a && x.LEVEL==a.LEVEL && x.FORMULA==a.FORMULA).map (fun a=>(x,a)) :=
        List.mem_map.mpr ⟨y,hy,eq⟩
      rcases uv with firstUV|tailUV
      · obtain ⟨z,hz,eq'⟩ := List.mem_map.mp firstUV
        have xu : x=u := congrArg Prod.fst eq'
        exact False.elim (wuFacts.2.2.1 (xw.symm.trans xu))
      · have listedV := (DLDS.Compression.Adaptive.pair_sound xs u v tailUV).2.1
        have ne : x≠v := by intro eq; exact nd.1 (by rw [eq]; exact listedV)
        have level : x.LEVEL=v.LEVEL := by rw [xw,wuFacts.2.2.2.1,uvFacts.2.2.2.1]
        have formula : x.FORMULA=v.FORMULA := by rw [xw,wuFacts.2.2.2.2,uvFacts.2.2.2.2]
        have emitWV : (w,v)∈(xs.filter fun a=>x != a && x.LEVEL==a.LEVEL && x.FORMULA==a.FORMULA).map (fun a=>(x,a)) := by
          apply List.mem_map.mpr
          exact ⟨v,by simp [listedV,ne,level,formula],by simp [xw]⟩
        exact ⟨pair_across_append emitWU tailUV,pair_across_append emitWV tailUV⟩
    · rcases uv with firstUV|tailUV
      · obtain ⟨y,hy,eq⟩ := List.mem_map.mp firstUV
        have xu : x=u := congrArg Prod.fst eq
        have listedU := (DLDS.Compression.Adaptive.pair_sound xs w u tail).2.1
        exact False.elim (nd.1 (xu ▸ listedU))
      · have result := ih nd.2 tail tailUV
        exact ⟨result.1.trans (List.sublist_append_right _ _),result.2.trans (List.sublist_append_right _ _)⟩

theorem not_before_head {α : Type} {tail : List α} {a b : α} (nodup : (b::tail).Nodup) (ne : a≠b) :
    ¬ [a,b]<+b::tail := by
  intro sub
  rcases List.sublist_cons_iff.mp sub with sub|⟨rest,eq,_⟩
  · exact (List.nodup_cons.mp nodup).1 (sub.subset (by simp))
  · exact ne (List.cons.inj eq).1

theorem pending_not_before (d : Graph) (phase : Phase) (nodup : d.NODES.Nodup)
    (p q : Vertex × Vertex) (rest : List (Vertex × Vertex))
    (head : pending phase d=p::rest) (ne : q≠p) (level : q.1.LEVEL=p.1.LEVEL)
    (keepP : (phase==.mde || !(pureHyp d p.1 && pureHyp d p.2))=true)
    (keepQ : (phase==.mde || !(pureHyp d q.1 && pureHyp d q.2))=true)
    (before : [q,p]<+DLDS.Compression.Adaptive.pairs d.NODES) : False := by
  let pred := fun z : Vertex × Vertex=>phase==.mde || !(pureHyp d z.1 && pureHyp d z.2)
  have filtered : [q,p]<+(DLDS.Compression.Adaptive.pairs d.NODES).filter pred := by
    have kp : pred p=true := keepP
    have kq : pred q=true := keepQ
    simpa only [List.filter_cons,kq,kp,if_true,List.filter_nil] using before.filter pred
  have sorted := List.pair_sublist_mergeSort
    (le:=fun a b : Vertex × Vertex=>decide (a.1.LEVEL≤b.1.LEVEL))
    (fun a b c h₁ h₂=>by simpa using Nat.le_trans (of_decide_eq_true h₁) (of_decide_eq_true h₂))
    (fun a b=>by simp only [Bool.or_eq_true,decide_eq_true_eq]; omega)
    (by simp [level]) filtered
  change [q,p]<+pending phase d at sorted
  rw [head] at sorted
  exact not_before_head (head ▸ pending_nodup d phase nodup) ne sorted

/-- Stable sorting and the real exclusion of pure-hypothesis pairs force
the selected left vertex to be the first occurrence of its horizontal class. -/
theorem pending_left_first (d : Graph) (phase : Phase) (nodup : d.NODES.Nodup)
    (u v : Vertex) (rest : List (Vertex × Vertex)) (head : pending phase d=(u,v)::rest) :
    ∀ w,(w,u)∉DLDS.Compression.Adaptive.pairs d.NODES := by
  have member : (u,v)∈pending phase d := by rw [head]; simp
  have kept : (u,v)∈DLDS.Compression.Adaptive.pairs d.NODES ∧
      (phase==.mde || !(pureHyp d u && pureHyp d v))=true := by
    simpa only [pending,List.mem_mergeSort,List.mem_filter] using member
  intro w wu
  have facts := DLDS.Compression.Adaptive.pair_sound d.NODES w u wu
  have ordered := pair_chain_order d.NODES nodup w u v wu kept.1
  have neq (x : Vertex) : (w,x)≠(u,v) := by intro eq; exact facts.2.2.1 (congrArg Prod.fst eq)
  cases phase with
  | mde => exact pending_not_before d .mde nodup (u,v) (w,u) rest head (neq u) facts.2.2.2.1 kept.2 (by simp) ordered.1
  | mue =>
    by_cases pure : pureHyp d u=true
    · have other : pureHyp d v=false := by simpa [pure] using kept.2
      exact pending_not_before d .mue nodup (u,v) (w,v) rest head (neq v) facts.2.2.2.1 kept.2 (by simp [other]) ordered.2
    · have notPure : pureHyp d u=false := Bool.eq_false_iff.mpr pure
      exact pending_not_before d .mue nodup (u,v) (w,u) rest head (neq u) facts.2.2.2.1 kept.2 (by simp [notPure]) ordered.1

end DLDS.Compression.Ancestry.Uniform
