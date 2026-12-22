import DLDS.Compression.SharingFamily.Uniform.MDE.Words
import DLDS.Compression.Ancestry.Transport
import DLDS.Compression.Rules.FanGraph
import DLDS.Compression.SharingFamily.Coherence
import DLDS.Compression.SharingFamily.FamilyStructure.WalkImages

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow.AuthorizedColourWalk
namespace DLDS.Compression.Ancestry

theorem map_walk {d target f change x word anchor} (mapping : EdgeMap d target f change)
    (colour : ∀ e,(change e).COLOUR=e.COLOUR) (walk : Walk d x word anchor) :
    Walk target (f x) word (f anchor) := by
  induction walk with
  | nil => exact .nil _
  | @cons e word anchor he tail ih =>
    have result := Walk.cons (mapping.member e he) (by simpa only [mapping.finish] using ih)
    simpa only [mapping.start,colour] using result

theorem singleton_tail {d : Graph} {a : Ancestral} {x : Vertex} {out : Deduction}
    (walk : Walk d a.END a.COLOURS a.START) (endpoint : a.END=x) (different : a.START≠x)
    (outgoing : DLDS.Compression.MixedEliminationContraction.outgoing d x=[out]) : Walk d out.END a.COLOURS.tail a.START := by
  cases wordsEq : a.COLOURS with
  | nil =>
    have eq : a.START=a.END := by
      simpa [DLDS.Compression.LeafAncestry.wordEnds,wordsEq] using walk_wordEnds walk
    exact False.elim (different (eq.trans endpoint))
  | cons c rest =>
    rw [endpoint,wordsEq] at walk
    obtain ⟨e,he,start,_,tail⟩ := DLDS.Compression.SharingFamily.WalkImages.walk_cons_view walk rfl
    have member := (DLDS.Compression.Fan.outgoing_member _ _ _).mpr ⟨he,start⟩
    rw [outgoing] at member
    have eq := List.mem_singleton.mp member
    simpa [wordsEq,eq] using tail

theorem mde_mapping (s : State) (u v : Vertex) (l r : Deduction) :
    EdgeMap s.graph (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)).graph
      (mdeLoc u v) (DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.MixedEliminationContraction.replacement u v)) := by
  refine ⟨?_,fun _=>rfl,fun _=>rfl⟩
  intro e he
  simp only [mdeState,DLDS.Compression.MixedEliminationContraction.rewrite,List.mem_eraseDups,List.mem_map]
  exact ⟨e,he,rfl⟩


theorem mde_realized (s : State) (u v : Vertex) (l r : Deduction)
    (before : Realized s.graph) (same : u.LEVEL=v.LEVEL)
    (rightOut : DLDS.Compression.MixedEliminationContraction.outgoing s.graph v=[r])
    (leftOut : u.COLLAPSED=false → DLDS.Compression.MixedEliminationContraction.outgoing s.graph u=[l])
    (anchors : ∀ a∈s.graph.PATHS,a.START≠u ∧ a.START≠v)
    (leftLevel : l.END.LEVEL+1=u.LEVEL) (rightLevel : r.END.LEVEL+1=v.LEVEL) :
    Realized (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)).graph := by
  have mapping := mde_mapping s u v l r
  have mapIt {x word anchor} (walk : Walk s.graph x word anchor) := map_walk mapping (fun _=>rfl) walk
  have fixedL : mdeLoc u v l.END=l.END := by
    apply _root_.DLDS.Compression.Ancestry.Uniform.mde_fixed <;> intro eq <;> have := congrArg Vertex.LEVEL eq <;> omega
  have fixedR : mdeLoc u v r.END=r.END := by
    apply _root_.DLDS.Compression.Ancestry.Uniform.mde_fixed <;> intro eq <;> have := congrArg Vertex.LEVEL eq <;> omega
  intro a ha
  simp only [mdeState,List.mem_eraseDups,List.mem_append,List.mem_map,DLDS.Compression.MixedEliminationContraction.rewrite] at ha
  rcases ha with ⟨prior,ho,rfl⟩ | ⟨prior,ho,rfl⟩
  · have fixedA := _root_.DLDS.Compression.Ancestry.Uniform.mde_fixed u v prior.START (anchors prior ho).1 (anchors prior ho).2
    unfold DLDS.Compression.MixedEliminationContraction.rewriteAncestor
    split
    · rename_i h
      have endpoint : prior.END=v := by simpa using h
      have tail := singleton_tail (before prior ho) endpoint (anchors prior ho).2 rightOut
      simpa only [fixedA,fixedR] using mapIt tail
    · split
      · rename_i h
        have both : u.COLLAPSED=false ∧ prior.END=u := by simpa using h
        have tail := singleton_tail (before prior ho) both.2 (anchors prior ho).1 (leftOut both.1)
        simpa only [fixedA,fixedL] using mapIt tail
      · exact mapIt (before prior ho)
  · exact mapIt (before prior ho)

set_option maxHeartbeats 800000 in
theorem prior_mde_realized (s : State) (u v : Vertex) (tag : DLDS.Compression.MdeTranscription.Rule) (d : Graph)
    (before : Realized s.graph) (same : u.LEVEL=v.LEVEL)
    (chosen : DLDS.Compression.MixedEliminationContraction.applyPair s.graph u v=some (tag,d)) : Realized (mdeState s u v d).graph := by
  unfold DLDS.Compression.MixedEliminationContraction.applyPair at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals
    cases chosen
    apply mde_realized s u v _ _ before same
    all_goals simp_all [DLDS.Compression.MixedEliminationContraction.ordinaryHypothesisEdge]

set_option maxHeartbeats 800000 in
theorem extended_mde_realized (s : State) (u v : Vertex) (z : State)
    (before : Realized s.graph) (same : u.LEVEL=v.LEVEL)
    (chosen : mdeExtended s u v=some z) : Realized z.graph := by
  unfold mdeExtended at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals
    cases chosen
    apply mde_realized s u v _ _ before same
    all_goals simp_all [DLDS.Compression.MixedEliminationContraction.ordinaryHypothesisEdge]

end DLDS.Compression.Ancestry
