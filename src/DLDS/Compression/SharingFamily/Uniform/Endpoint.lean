import DLDS.Compression.SharingFamily.Uniform.Coverage.SourceMaps

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

def NearCollapsed (d : Graph) (x : Vertex) : Prop :=
  x.COLLAPSED=true ∨ ∃ e∈d.EDGES,e.START=x ∧ e.END.COLLAPSED=true

def RecordOrigins (d : Graph) : Prop := ∀ a∈d.PATHS,NearCollapsed d a.END

theorem CollapseMap.collapsed_forward {d target u v fresh f change}
    (m : CollapseMap d target u v fresh f change) {x} (prior : x.COLLAPSED=true) : (f x).COLLAPSED=true := by
  rw [m.point]
  split <;> first | exact m.collapsed | exact prior

theorem CollapseMap.near_forward {d target u v fresh f change}
    (m : CollapseMap d target u v fresh f change) {x} (prior : NearCollapsed d x) : NearCollapsed target (f x) := by
  rcases prior with flag|⟨e,he,start,flag⟩
  · exact Or.inl (m.collapsed_forward flag)
  · exact Or.inr ⟨change e,m.member e he,by rw [m.start,start],by rw [m.finish]; exact m.collapsed_forward flag⟩

theorem carry_origin {d target u v fresh f change}
    (m : CollapseMap d target u v fresh f change) {a} (prior : NearCollapsed d a.END)
    (b : Ancestral) (member : b∈carry d change f a) : NearCollapsed target b.END := by
  obtain ⟨w,_,rfl⟩ := List.mem_map.mp member
  exact m.near_forward prior

theorem side_origin {d target u v fresh f change}
    (m : CollapseMap d target u v fresh f change) (before : RecordOrigins d)
    (x : Vertex) (selected : f x=fresh) (kind : DLDS.Compression.Contraction.Kind)
    (b : Ancestral) (member : b∈side d f change x kind) : NearCollapsed target b.END := by
  simp only [side] at member
  split at member
  · contradiction
  · split at member
    · obtain ⟨a,ha,hb⟩ := List.mem_flatMap.mp member
      exact carry_origin m (before a (List.mem_filter.mp ha).1) b hb
    · have near (e : Deduction) (he : e∈_root_.DLDS.Compression.MixedEliminationContraction.incoming d x) : NearCollapsed target (f e.START) := by
        have endEq : e.END=x := by simpa using (List.mem_filter.mp he).2
        exact Or.inr ⟨change e,m.member e (List.mem_filter.mp he).1,m.start e,
          by rw [m.finish,endEq,selected]; exact m.collapsed⟩
      split at member
      · simp only [List.mem_flatMap,List.mem_map] at member
        obtain ⟨e,he,out,_,rfl⟩ := member
        exact near e he
      · simp only [List.mem_flatMap,List.mem_map] at member
        obtain ⟨a,ha,e,he,w,_,rfl⟩ := member
        exact near e he

theorem deduction_origins (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (before : RecordOrigins s.graph) (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) :
    RecordOrigins (deduction s u v p).graph := by
  have mapping := deduction_collapse s u v p matched
  intro b hb
  simp only [deduction,deductionGraph,List.mem_eraseDups,records,List.mem_append] at hb
  rcases hb with (kept|left)|right
  · obtain ⟨a,ha,hb⟩ := List.mem_flatMap.mp kept
    exact carry_origin mapping (before a (List.mem_filter.mp ha).1) b hb
  · exact side_origin mapping before u mapping.left p.leftKind b left
  · exact side_origin mapping before v mapping.right p.rightKind b right

theorem fan_origins (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (different : u≠v) (same : u.FORMULA=v.FORMULA)
    (before : RecordOrigins s.graph) (matched : DLDS.Compression.Fan.plan s u v=.ok p) :
    RecordOrigins (DLDS.Compression.Fan.applyPlan s u v p).graph := by
  have mapping := fan_collapse s u v p different same matched
  intro b hb
  simp only [DLDS.Compression.Fan.applyPlan,DLDS.Compression.Fan.graph,List.mem_eraseDups,List.mem_map,DLDS.Compression.Fan.records,List.mem_append] at hb
  obtain ⟨a,(kept|moved)|updated,rfl⟩ := hb
  · exact mapping.near_forward (before a (List.mem_filter.mp kept).1)
  · obtain ⟨prior,ho,rfl⟩ := moved
    exact Or.inl (by change (location u v v).COLLAPSED=true; rw [mapping.right]; exact mapping.collapsed)
  · cases List.mem_singleton.mp updated
    exact Or.inl (by change (location u v v).COLLAPSED=true; rw [mapping.right]; exact mapping.collapsed)

theorem recolour_origins (s : State) (selected : Deduction) (before : RecordOrigins s.graph) :
    RecordOrigins (DLDS.Compression.JointRecolour.apply s selected).graph := by
  intro a ha
  simp only [DLDS.Compression.JointRecolour.apply,DLDS.Compression.JointRecolour.graph,List.mem_eraseDups,
    DLDS.Compression.JointRecolour.records,List.mem_flatMap,List.mem_map] at ha
  obtain ⟨prior,ho,w,_,rfl⟩ := ha
  rcases before prior ho with flag|⟨e,he,start,flag⟩
  · exact Or.inl flag
  · refine Or.inr ⟨DLDS.Compression.JointRecolour.edgeMap selected e,?_,?_,?_⟩
    · simp only [DLDS.Compression.JointRecolour.apply,DLDS.Compression.JointRecolour.graph,List.mem_eraseDups,List.mem_map]
      exact ⟨e,he,rfl⟩
    · simpa using start
    · simpa using flag

theorem joint_origins (s : State) (u v : Vertex) (z : State)
    (different : u≠v) (same : u.FORMULA=v.FORMULA) (before : RecordOrigins s.graph)
    (chosen : joint s u v=some z) : RecordOrigins z.graph := by
  simp only [joint,Bind.bind,Option.bind] at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error message => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption] at chosen
    repeat' first | contradiction | split at chosen | dsimp at chosen
    all_goals cases chosen; exact recolour_origins _ _ (fan_origins s u v p different same before hp)

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_next_origins {s u v name z} (before : RecordOrigins s.graph)
    (different : u≠v) (same : u.FORMULA=v.FORMULA) (chosen : next .mue s u v=some (name,z)) : RecordOrigins z.graph := by
  simp only [next] at chosen
  split at chosen
  · rename_i p hp
    split at chosen
    · cases chosen; exact deduction_origins s u v p before hp
    · contradiction
  · cases h : joint s u v with
    | none => simp [h] at chosen
    | some out =>
      simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
      rcases chosen with ⟨rfl,rfl⟩
      exact joint_origins s u v out different same before h

theorem mue_action_origins {s u v rest} (before : RecordOrigins s.graph)
    (head : pending .mue s.graph=(u,v)::rest) (a : DLDS.Compression.Adaptive.Action s)
    (chosen : action .mue s u v=some a) : RecordOrigins a.next.graph := by
  have pair := pending_pair .mue s.graph u v (by rw [head]; simp)
  unfold action at chosen
  cases h : next .mue s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact mue_next_origins before pair.2.2.1 pair.2.2.2.2 h
    · contradiction

theorem mue_trace_origins {s z} (trace : Trace .mue s z) (before : RecordOrigins s.graph) : RecordOrigins z.graph := by
  induction trace with
  | refl => exact before
  | @step s z u v rest a head chosen tail ih => exact ih (mue_action_origins before head a chosen)

theorem initial_origins (k : Nat) : RecordOrigins (initial k).graph := by
  intro a ha
  change a∈(DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph (DLDS.Size.SharingFamily.tree k)).PATHS at ha
  rw [DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph_paths] at ha
  contradiction

end DLDS.Compression.Ancestry.AncestrySchedule
