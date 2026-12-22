import DLDS.Compression.SharingFamily.Uniform.MDE.Normal
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.SelectedTrace

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

theorem source_ordinary {k s} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (sources : PureSources s.graph)
    (x : Vertex) (listed : x∈s.graph.NODES) (pure : pureHyp s.graph x=true)
    (e : Deduction) (member : e∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph x) :
    DLDS.Compression.MixedEliminationContraction.ordinaryHypothesisEdge s.graph x e=true := by
  have actual := (DLDS.Compression.Fan.outgoing_member _ _ _).mp member
  have fields := (sources x listed pure).1 e actual.1 actual.2
  have level := frame.levels e actual.1
  have attached := (frame.incidence.attached e actual.1).2
  rw [actual.2] at level
  simp [DLDS.Compression.MixedEliminationContraction.ordinaryHypothesisEdge,fields.1,fields.2,attached,level]

theorem outgoing_exists {k s} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (x : Vertex)
    (listed : x∈s.graph.NODES) (positive : 0<x.LEVEL) : DLDS.Compression.MixedEliminationContraction.outgoing s.graph x≠[] := by
  obtain ⟨e,he,start⟩ := frame.shape.2.2 x listed positive
  exact List.ne_nil_of_mem ((DLDS.Compression.Fan.outgoing_member _ _ _).mpr ⟨he,start⟩)

theorem source_singleton {s : State} (sources : PureSources s.graph) (edges : s.graph.EDGES.Nodup)
    (x : Vertex) (listed : x∈s.graph.NODES) (pure : pureHyp s.graph x=true)
    (fresh : x.COLLAPSED=false) (nonempty : DLDS.Compression.MixedEliminationContraction.outgoing s.graph x≠[]) :
    ∃ e,DLDS.Compression.MixedEliminationContraction.outgoing s.graph x=[e] := by
  have nodup : (DLDS.Compression.MixedEliminationContraction.outgoing s.graph x).Nodup := edges.filter _
  cases out : DLDS.Compression.MixedEliminationContraction.outgoing s.graph x with
  | nil => exact False.elim (nonempty out)
  | cons e rest =>
    have tailEmpty : rest=[] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro g hg
      have em : e∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph x := by rw [out]; simp
      have gm : g∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph x := by rw [out]; simp [hg]
      have ep := (DLDS.Compression.Fan.outgoing_member _ _ _).mp em
      have gp := (DLDS.Compression.Fan.outgoing_member _ _ _).mp gm
      have eq := (sources x listed pure).2 fresh e ep.1 g gp.1 ep.2 gp.2
      rw [out] at nodup
      exact (List.nodup_cons.mp nodup).1 (eq ▸ hg)
    exact ⟨e,by simpa [tailEmpty] using out⟩

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mde_ready {k s u v rest} (frame : Frame k s) (anchors : Anchored s.graph)
    (sources : PureSources s.graph) (freshRight : RightFresh s.graph.NODES) (edges : s.graph.EDGES.Nodup)
    (finished : pending .mue s.graph=[]) (head : pending .mde s.graph=(u,v)::rest) :
    ∃ a,action .mde s u v=some a := by
  have member : (u,v)∈pending .mde s.graph := by rw [head]; simp
  have pair := pending_pair .mde s.graph u v member
  have pure := mde_pair_pure s.graph u v finished member
  have positive := pending_positive frame member
  have raw : (u,v)∈DLDS.Compression.Adaptive.pairs s.graph.NODES := by simpa [pending] using member
  have fresh := freshRight u v raw
  have leftNonempty := outgoing_exists frame u pair.1 positive
  have rightNonempty := outgoing_exists frame v pair.2.1 (by omega)
  obtain ⟨r,rightOut⟩ := source_singleton sources edges v pair.2.1 pure.2 fresh rightNonempty
  cases leftOut : DLDS.Compression.MixedEliminationContraction.outgoing s.graph u with
  | nil => exact False.elim (leftNonempty leftOut)
  | cons l others =>
    have fan : u.COLLAPSED=true ∨ others=[] := by
      cases flag : u.COLLAPSED with
      | true => exact Or.inl rfl
      | false =>
        obtain ⟨e,single⟩ := source_singleton sources edges u pair.1 pure.1 flag leftNonempty
        exact Or.inr (by simpa using congrArg List.tail (leftOut.symm.trans single))
    apply mde_action_available frame anchors head finished fresh l r others leftOut rightOut fan
    · exact source_ordinary frame sources u pair.1 pure.1
    · apply source_ordinary frame sources v pair.2.1 pure.2 r
      rw [rightOut]; simp

theorem mde_trace_action (k : Nat) (middle s : State)
    (first : Trace .mue (initial k) middle) (finished : pending .mue middle.graph=[])
    (second : Trace .mde middle s) (u v : Vertex) (rest : List (Vertex × Vertex))
    (head : pending .mde s.graph=(u,v)::rest) : ∃ a,action .mde s u v=some a := by
  have firstFrame := trace_frame first (initial_frame k)
  have frame := trace_frame second firstFrame
  have anchors := trace_anchored second (trace_anchored first (initial_anchored k))
  have firstSources := trace_sources first (initial_frame k) (initial_sources k).1 (initial_sources k).2
  have sources := trace_sources second firstFrame firstSources.1 firstSources.2
  have firstSelection := trace_selection first (initial_frame k) (initial_selection k).1 (initial_selection k).2
  have selection := trace_selection second firstFrame firstSelection.1 firstSelection.2
  exact mde_ready frame anchors sources.2 selection.1 selection.2 (trace_mde_normal second firstFrame finished) head

theorem phase_blocked (phase : Phase) (s : State) (blocked : (runPhase phase s).status=.blocked) :
    ∃ u v rest,pending phase (runPhase phase s).state.graph=(u,v)::rest ∧
      action phase (runPhase phase s).state u v=none := by
  have aux : ∀ n s,s.graph.NODES.length=n → (runPhase phase s).status=.blocked →
      ∃ u v rest,pending phase (runPhase phase s).state.graph=(u,v)::rest ∧
        action phase (runPhase phase s).state u v=none := by
    intro n
    induction n using Nat.strong_induction_on with
    | h n ih =>
      intro s hn failed
      by_cases pass : (!sharedGate s)=true
      · have status : (runPhase phase s).status=.semanticFailure := by rw [runPhase]; simp [pass]
        rw [status] at failed
        contradiction
      · cases head : pending phase s.graph with
        | nil =>
          have status : (runPhase phase s).status=.complete := by rw [runPhase]; simp [pass,head]
          rw [status] at failed
          contradiction
        | cons pair rest =>
          rcases pair with ⟨u,v⟩
          cases chosen : action phase s u v with
          | none =>
            have state : (runPhase phase s).state=s := by rw [runPhase]; simp [pass,head,chosen]
            exact state.symm ▸ (show ∃ u v rest,pending phase s.graph=(u,v)::rest ∧ action phase s u v=none from ⟨u,v,rest,head,chosen⟩)
          | some a =>
            have state : (runPhase phase s).state=(runPhase phase a.next).state := by rw [runPhase]; simp [pass,head,chosen]
            have status : (runPhase phase s).status=(runPhase phase a.next).status := by rw [runPhase]; simp [pass,head,chosen]
            exact state.symm ▸ ih a.next.graph.NODES.length (hn ▸ a.decreases) a.next rfl (status.symm.trans failed)
  exact aux _ s rfl blocked


end DLDS.Compression.Ancestry.AncestrySchedule
