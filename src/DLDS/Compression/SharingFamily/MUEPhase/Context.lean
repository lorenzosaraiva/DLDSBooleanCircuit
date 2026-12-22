import DLDS.Compression.Ancestry.Coverage
import DLDS.Compression.SharingFamily.MUEPhase.OrderedInputs
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.IntroductionTrace

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

def FreshContext (d : Graph) : Prop :=
  ∀ x∈d.NODES,x.COLLAPSED=false → ∀ e∈d.EDGES,e.START=x → e.END.COLLAPSED=true →
    (∃ a∈d.PATHS,a.END=x) ∨ ∃ w g,(w,x)∈DLDS.Compression.Adaptive.pairs d.NODES ∧
      g∈d.EDGES ∧ g.START=w ∧ g.END=e.END

theorem initial_fresh_context (k : Nat) : FreshContext (initial k).graph := by
  intro x hx flag e he start collapsed
  have listed := ((DLDS.Compression.Ancestry.AncestrySchedule.initial_frame k).incidence.attached e he).2
  have fresh := DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph_nodes_uncollapsed (DLDS.Size.SharingFamily.tree k) e.END listed
  rw [fresh] at collapsed
  contradiction

theorem fresh_kind_hyp_empty (d : Graph) (x : Vertex)
    (recognized : DLDS.Compression.Contraction.freshKind d x=some .hypothesis) : _root_.DLDS.Compression.MixedEliminationContraction.incoming d x=[] := by
  unfold DLDS.Compression.Contraction.freshKind at recognized
  repeat' first | contradiction | split at recognized | dsimp at recognized
  all_goals simp_all

theorem side_input_record (d : Graph) (f : Vertex→Vertex) (change : Deduction→Deduction)
    (x : Vertex) (kind : DLDS.Compression.Contraction.Kind)
    (recognized : DLDS.Compression.Contraction.freshKind d x=some kind)
    (output : _root_.DLDS.Compression.MixedEliminationContraction.outgoing d x≠[]) (e : Deduction)
    (input : e∈_root_.DLDS.Compression.MixedEliminationContraction.incoming d x) :
    ∃ a∈side d f change x kind,a.END=f e.START := by
  have derived : kind≠.extended ∧ kind≠.hypothesis := by
    constructor
    · intro eq; exact fresh_not_extended d x (eq ▸ recognized)
    · intro eq
      have empty := fresh_kind_hyp_empty d x (eq ▸ recognized)
      simpa [empty] using input
  by_cases empty : _root_.DLDS.Compression.MixedEliminationContraction.arriving d x=[]
  · obtain ⟨out,ho⟩ := List.exists_mem_of_ne_nil _ output
    exact ⟨path (f out.END) (f e.START) [(change e).COLOUR,(change out).COLOUR],
      fresh_record d f change x kind e out derived empty input ho,rfl⟩
  · obtain ⟨a,ha⟩ := List.exists_mem_of_ne_nil _ empty
    obtain ⟨w,hw,member⟩ := moved_record d f change x kind a e derived ha input
    exact ⟨path (f a.START) (f e.START) ((change e).COLOUR::w),member,rfl⟩

theorem deduction_retained_endpoint (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (a : Ancestral) (member : a∈s.graph.PATHS) (au : a.END≠u) (av : a.END≠v) :
    ∃ b∈(deduction s u v p).graph.PATHS,b.END=location u v a.END := by
  obtain ⟨b,hb,_,ending⟩ := kept_record s.graph u v p a member (by simp [au,av])
  exact ⟨b,hb,ending⟩

theorem deduction_fresh_input_record (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p)
    (leftOutput : _root_.DLDS.Compression.MixedEliminationContraction.outgoing s.graph u≠[]) (e : Deduction)
    (he : e∈s.graph.EDGES) (target : e.END=u ∨ e.END=v) (fresh : e.END.COLLAPSED=false) :
    ∃ a∈(deduction s u v p).graph.PATHS,a.END=location u v e.START := by
  have boundary := DLDS.Flow.Fusion.matched_boundary _ _ _ _ matched
  rcases target with left|right
  · have recognized : DLDS.Compression.Contraction.freshKind s.graph u=some p.leftKind := by
      have h := boundary.leftKind
      simpa only [← left,fresh,Bool.false_eq_true,ite_false] using h
    obtain ⟨a,ha,ending⟩ := side_input_record s.graph (location u v) (transportDeduction u v p)
      u p.leftKind recognized leftOutput e (by simp [_root_.DLDS.Compression.MixedEliminationContraction.incoming,he,left])
    refine ⟨a,?_,ending⟩
    simp only [deduction,deductionGraph,List.mem_eraseDups,records,List.mem_append]
    exact Or.inl (Or.inr ha)
  · have output : _root_.DLDS.Compression.MixedEliminationContraction.outgoing s.graph v≠[] := by simp [boundary.outgoingRight]
    obtain ⟨a,ha,ending⟩ := side_input_record s.graph (location u v) (transportDeduction u v p)
      v p.rightKind boundary.rightKind output e (by simp [_root_.DLDS.Compression.MixedEliminationContraction.incoming,he,right])
    refine ⟨a,?_,ending⟩
    simp only [deduction,deductionGraph,List.mem_eraseDups,records,List.mem_append]
    exact Or.inr ha

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_context_transfer {k s u v rest name z} (frame : Frame k s)
    (before : FreshContext s.graph) (head : pending .mue s.graph=(u,v)::rest)
    (chosen : next .mue s u v=some (name,z))
    (kept : ∀a∈s.graph.PATHS,a.END≠u → a.END≠v →
      ∃b∈z.graph.PATHS,b.END=location u v a.END)
    (updatedInput : ∀e∈s.graph.EDGES,(e.END=u ∨ e.END=v) → e.END.COLLAPSED=false →
      (∃a∈z.graph.PATHS,a.END=location u v e.START) ∨
        ∃w g,(w,location u v e.START)∈DLDS.Compression.Adaptive.pairs z.graph.NODES ∧
          g∈z.graph.EDGES ∧ g.START=w ∧ g.END=location u v e.END) : FreshContext z.graph := by
  have selected := pending_pair .mue s.graph u v (by rw [head]; simp)
  have raw : (u,v)∈DLDS.Compression.Adaptive.pairs s.graph.NODES := by
    exact (List.mem_filter.mp (List.mem_mergeSort.mp (show (u,v)∈pending .mue s.graph by rw [head]; simp))).1
  obtain ⟨change,mapping⟩ := mue_next_map selected.2.2.1 selected.2.2.2.2 chosen
  intro x hx fresh e he source collapsed
  have ne : x≠DLDS.Compression.Contraction.replacement u v := by
    intro eq; simp [eq,DLDS.Compression.Contraction.replacement] at fresh
  obtain ⟨prior,ho,rfl⟩ := mapping.edges e he
  have source' : location u v prior.START=x := (mapping.start prior).symm.trans source
  have sourceEq : prior.START=x := (mapping.fixed (by simpa [source'] using ne)).symm.trans source'
  have fixed : location u v x=x := by simpa only [sourceEq] using source'
  have xu : x≠u := by intro eq; apply ne; rw [← fixed,eq,mapping.left]
  have xv : x≠v := by intro eq; apply ne; rw [← fixed,eq,mapping.right]
  have listed : x∈s.graph.NODES := by simpa only [sourceEq] using (frame.incidence.attached prior ho).1
  by_cases priorCollapsed : prior.END.COLLAPSED=true
  · rcases before x listed fresh prior ho sourceEq priorCollapsed with record|earlier
    · obtain ⟨a,ha,endEq⟩ := record
      obtain ⟨b,hb,ending⟩ := kept a ha (by simpa [endEq] using xu) (by simpa [endEq] using xv)
      exact Or.inl ⟨b,hb,by simpa only [endEq,fixed] using ending⟩
    · obtain ⟨w,g,hw,hg,gs,ge⟩ := earlier
      have hy := earlier_location_survives (List.Nodup.of_map Vertex.NUMBER frame.numbers)
        raw hw xu xv fresh
      exact Or.inr ⟨location u v w,change g,by simpa only [next_location_nodes chosen,fixed] using hy,
        mapping.member g hg,by rw [mapping.start,gs],by rw [mapping.finish,mapping.finish,ge]⟩
  · have priorFresh : prior.END.COLLAPSED=false := by cases flag : prior.END.COLLAPSED <;> simp_all
    have selectedEnd : prior.END=u ∨ prior.END=v := by
      by_contra outside
      have endFixed : location u v prior.END=prior.END := by simp [mapping.point,outside]
      rw [mapping.finish,endFixed,priorFresh] at collapsed
      contradiction
    simpa only [sourceEq,fixed,mapping.finish] using updatedInput prior ho selectedEnd priorFresh

end DLDS.Compression.Ancestry.AncestrySchedule
