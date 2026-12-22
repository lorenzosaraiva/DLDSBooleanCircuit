import DLDS.Compression.SharingFamily.Uniform.Fresh

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow.AuthorizedColourWalk
namespace DLDS.Compression.Ancestry.Uniform

def NonemptyPaths (d : Graph) : Prop := ∀a∈d.PATHS,a.COLOURS≠[]

theorem transport_image_length (d : Graph) (change : Deduction→Deduction) (x : Vertex)
    (word : ColourPath) (target : Vertex) (out : ColourPath) (member : out∈images d change x word target) : out.length=word.length := by
  induction word generalizing x out with
  | nil =>
    simp only [images] at member
    split at member
    · simpa using List.mem_singleton.mp member
    · contradiction
  | cons c rest ih =>
    simp only [images,List.mem_flatMap,List.mem_map] at member
    obtain ⟨e,_,tail,ht,rfl⟩ := member
    simp [ih e.END tail ht]

theorem transport_word_length (d : Graph) (change : Deduction→Deduction) (a : Ancestral)
    (word : ColourPath) (member : word∈words d change a) : word.length=a.COLOURS.length := by
  simp only [words] at member
  split at member
  · rw [List.mem_singleton.mp member]
  · exact transport_image_length d change a.END a.COLOURS a.START word member

theorem carry_nonempty (d : Graph) (change : Deduction→Deduction) (f : Vertex→Vertex) (a b : Ancestral)
    (prior : a.COLOURS≠[]) (member : b∈carry d change f a) : b.COLOURS≠[] := by
  obtain ⟨word,hw,rfl⟩ := List.mem_map.mp member
  have length := transport_word_length d change a word hw
  intro empty
  change word=[] at empty
  rw [empty] at length
  exact prior (List.eq_nil_of_length_eq_zero length.symm)

theorem side_nonempty (d : Graph) (f : Vertex→Vertex) (change : Deduction→Deduction)
    (before : NonemptyPaths d) (x : Vertex) (kind : DLDS.Compression.Contraction.Kind) (a : Ancestral)
    (member : a∈side d f change x kind) : a.COLOURS≠[] := by
  simp only [side] at member
  split at member
  · contradiction
  · split at member
    · obtain ⟨prior,ho,ha⟩ := List.mem_flatMap.mp member
      exact carry_nonempty d change f prior a (before prior (List.mem_filter.mp ho).1) ha
    · split at member
      · simp only [List.mem_flatMap,List.mem_map] at member
        obtain ⟨e,_,out,_,rfl⟩ := member
        simp
      · simp only [List.mem_flatMap,List.mem_map] at member
        obtain ⟨prior,_,e,_,word,_,rfl⟩ := member
        simp

theorem deduction_nonempty_paths (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (before : NonemptyPaths s.graph) : NonemptyPaths (deduction s u v p).graph := by
  intro a ha
  have member := List.mem_eraseDups.mp ha
  change a∈records s.graph u v p at member
  simp only [records,List.mem_append] at member
  rcases member with (kept|left)|right
  · obtain ⟨prior,ho,ha⟩ := List.mem_flatMap.mp kept
    exact carry_nonempty _ _ _ prior a (before prior (List.mem_filter.mp ho).1) ha
  · exact side_nonempty _ _ _ before _ _ a left
  · exact side_nonempty _ _ _ before _ _ a right

theorem fan_nonempty_paths (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (before : NonemptyPaths s.graph) : NonemptyPaths (DLDS.Compression.Fan.applyPlan s u v p).graph := by
  intro a ha
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp ha)
  change prior.COLOURS≠[]
  simp only [DLDS.Compression.Fan.records,List.mem_append,List.mem_singleton] at ho
  rcases ho with (kept|moved)|updated
  · exact before prior (List.mem_filter.mp kept).1
  · obtain ⟨record,_,rfl⟩ := List.mem_map.mp moved; simp
  · rw [updated]; simp

theorem recolour_nonempty_paths (s : State) (selected : Deduction) (before : NonemptyPaths s.graph) :
    NonemptyPaths (DLDS.Compression.JointRecolour.apply s selected).graph := by
  intro a ha
  obtain ⟨prior,ho,ha⟩ := List.mem_flatMap.mp (List.mem_eraseDups.mp ha)
  obtain ⟨word,hw,rfl⟩ := List.mem_map.mp ha
  have length := DLDS.Compression.JointRecolour.image_length s.graph selected prior.END prior.COLOURS prior.START word hw
  intro empty
  change word=[] at empty
  rw [empty] at length
  exact before prior ho (List.eq_nil_of_length_eq_zero length.symm)

theorem joint_nonempty_paths (s : State) (u v : Vertex) (z : State)
    (before : NonemptyPaths s.graph) (chosen : joint s u v=some z) : NonemptyPaths z.graph := by
  unfold joint at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error msg => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption,Bind.bind,Option.bind] at chosen
    cases hc : p.common with
    | nil => simp [hc] at chosen
    | cons common rest =>
      simp only [hc] at chosen
      split at chosen
      · contradiction
      · split at chosen
        · cases chosen; exact recolour_nonempty_paths _ _ (fan_nonempty_paths s u v p before)
        · contradiction

theorem fresh_arrival_zero (s : State) (realized : Realized s.graph) (nonempty : NonemptyPaths s.graph)
    (ports : FreshPorts s.graph) (x : Vertex) (listed : x∈s.graph.NODES) (fresh : x.COLLAPSED=false)
    (a : Ancestral) (member : a∈_root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph x) : a.COLOURS.head?=some 0 := by
  have prior := (List.mem_filter.mp member).1
  have endpoint : a.END=x := by simpa using (List.mem_filter.mp member).2
  cases word : a.COLOURS with
  | nil => exact False.elim (nonempty a prior word)
  | cons c tail =>
    obtain ⟨e,he,source,colour,_⟩ := DLDS.Compression.SharingFamily.WalkImages.walk_cons_view (realized a prior) word
    have zero := (ports x listed fresh).1 e he (source.trans endpoint)
    simp [colour.symm.trans zero.1]

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_next_nonempty_paths {s u v name z} (before : NonemptyPaths s.graph)
    (chosen : next .mue s u v=some (name,z)) : NonemptyPaths z.graph := by
  simp only [next] at chosen
  split at chosen
  · rename_i p hp
    split at chosen
    · cases chosen; exact deduction_nonempty_paths s u v p before
    · contradiction
  · cases h : joint s u v with
    | none => simp [h] at chosen
    | some out =>
      simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
      rcases chosen with ⟨rfl,rfl⟩
      exact joint_nonempty_paths s u v out before h

theorem mue_action_nonempty_paths {s u v} (before : NonemptyPaths s.graph) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : action .mue s u v=some a) : NonemptyPaths a.next.graph := by
  unfold action at chosen
  cases h : next .mue s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact mue_next_nonempty_paths before h
    · contradiction

theorem mue_trace_nonempty_paths {s z} (trace : Trace .mue s z) (before : NonemptyPaths s.graph) : NonemptyPaths z.graph := by
  induction trace with
  | refl => exact before
  | @step s z u v rest a head chosen tail ih => exact ih (mue_action_nonempty_paths before a chosen)

theorem initial_nonempty_paths (k : Nat) : NonemptyPaths (initial k).graph := by intro a ha; contradiction

theorem mue_arrival_heads {k s} (trace : Trace .mue (initial k) s)
    (x : Vertex) (listed : x∈s.graph.NODES) (fresh : x.COLLAPSED=false) :
    ∀a∈_root_.DLDS.Compression.MixedEliminationContraction.arriving s.graph x,a.COLOURS.head?=some 0 :=
  fresh_arrival_zero s (trace_frame trace (initial_frame k)).realized
    (mue_trace_nonempty_paths trace (initial_nonempty_paths k)) (mue_trace_ports trace (initial_ports k)) x listed fresh

end DLDS.Compression.Ancestry.AncestrySchedule
