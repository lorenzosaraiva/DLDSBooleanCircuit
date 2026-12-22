import DLDS.Compression.SharingFamily.Uniform.Anchors
import DLDS.Compression.SharingFamily.Uniform.Progress
import DLDS.Size.Graph.SimpleFusion

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow.AuthorizedColourWalk
namespace DLDS.Compression.Ancestry.Uniform

theorem no_pure_anchors (d : Graph) (before : Anchored d) (u v : Vertex)
    (left : pureHyp d u=true) (right : pureHyp d v=true) :
    d.PATHS.any (fun a => a.START==u || a.START==v)=false := by
  apply List.any_eq_false.mpr
  intro a ha
  simp [pure_no_anchor left (before a ha),pure_no_anchor right (before a ha)]

theorem pure_arrivals (d : Graph) (x : Vertex)
    (levels : _root_.DLDS.Flow.UnitLevels d) (realized : Realized d) (anchors : Anchored d)
    (attached : DLDS.Compression.SimpleFusion.Attached d) (pure : pureHyp d x=true)
    (zero : ∀ e∈DLDS.Compression.MixedEliminationContraction.outgoing d x,e.COLOUR=0) :
    (DLDS.Compression.MixedEliminationContraction.arriving d x).all (fun a =>
      a.COLOURS.head?==some 0 && d.NODES.contains a.START && a.START.LEVEL<x.LEVEL)=true := by
  apply List.all_eq_true.mpr
  intro a ha
  have member := (List.mem_filter.mp ha).1
  have endpoint : a.END=x := by simpa using (List.mem_filter.mp ha).2
  have different := pure_no_anchor pure (anchors a member)
  have walk := realized a member
  have ne : a.COLOURS≠[] := by
    intro empty
    have eq : a.START=a.END := by simpa [DLDS.Compression.LeafAncestry.wordEnds,empty] using walk_wordEnds walk
    exact different (eq.trans endpoint)
  have colour : a.COLOURS.head?=some 0 := by
    cases eq : a.COLOURS with
    | nil => exact False.elim (ne eq)
    | cons c tail =>
      rw [endpoint,eq] at walk
      obtain ⟨e,he,start,colour,_⟩ := DLDS.Compression.SharingFamily.WalkImages.walk_cons_view walk rfl
      have ze := zero e ((DLDS.Compression.Fan.outgoing_member _ _ _).mpr ⟨he,start⟩)
      simp [eq,← colour,ze]
  obtain ⟨edge,he,endEq⟩ := anchors a member
  have listed : a.START∈d.NODES := endEq ▸ (attached edge he).2
  have bound := DLDS.Flow.AuthorizedColourWalk.level levels walk
  have positive : 0<a.COLOURS.length := by
    cases eq : a.COLOURS with
    | nil => exact False.elim (ne eq)
    | cons c tail => simp [eq]
  have lower : a.START.LEVEL<x.LEVEL := by rw [endpoint] at bound; omega
  simp [colour,listed,lower]

theorem mde_pair_pure (d : Graph) (u v : Vertex)
    (finished : pending .mue d=[]) (member : (u,v)∈pending .mde d) :
    pureHyp d u=true ∧ pureHyp d v=true := by
  have pair : (u,v)∈DLDS.Compression.Adaptive.pairs d.NODES := by
    simpa [pending] using member
  by_contra h
  have keep : (!(pureHyp d u && pureHyp d v))=true := by
    cases a : pureHyp d u <;> cases b : pureHyp d v <;> simp_all
  have impossible : (u,v)∈pending .mue d := by
    simp only [pending,List.mem_mergeSort,List.mem_filter]
    exact ⟨pair,by simpa using keep⟩
  simpa [finished] using impossible

theorem pending_positive {k s phase u v} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s)
    (member : (u,v)∈pending phase s.graph) : 0<u.LEVEL := by
  have pair := pending_pair phase s.graph u v member
  by_contra h
  have ul : u.LEVEL=0 := by omega
  have vl : v.LEVEL=0 := by omega
  exact pair.2.2.1 ((frame.shape.2.1 u pair.1 ul).trans (frame.shape.2.1 v pair.2.1 vl).symm)

theorem extended_available {k s u v} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (anchors : Anchored s.graph)
    (member : (u,v)∈pending .mde s.graph) (finished : pending .mue s.graph=[])
    (fresh : v.COLLAPSED=false) (l r : Deduction) (rest : List Deduction)
    (leftOut : DLDS.Compression.MixedEliminationContraction.outgoing s.graph u=l::rest)
    (rightOut : DLDS.Compression.MixedEliminationContraction.outgoing s.graph v=[r])
    (fan : u.COLLAPSED=true ∨ rest=[])
    (leftOrdinary : ∀ e∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph u,DLDS.Compression.MixedEliminationContraction.ordinaryHypothesisEdge s.graph u e=true)
    (rightOrdinary : DLDS.Compression.MixedEliminationContraction.ordinaryHypothesisEdge s.graph v r=true) :
    mdeExtended s u v=some (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)) := by
  have pair := pending_pair .mde s.graph u v member
  have pure := mde_pair_pure s.graph u v finished member
  have positive := pending_positive frame member
  have unanchored := no_pure_anchors s.graph anchors u v pure.1 pure.2
  have leftArrival := pure_arrivals s.graph u frame.levels frame.realized anchors frame.incidence.attached pure.1
    (fun e he=>by have h:=leftOrdinary e he; simp only [DLDS.Compression.MixedEliminationContraction.ordinaryHypothesisEdge,Bool.and_eq_true,beq_iff_eq] at h; exact h.1.1.1)
  have rightArrival := pure_arrivals s.graph v frame.levels frame.realized anchors frame.incidence.attached pure.2
    (fun e he=>by
      rw [rightOut] at he
      cases List.mem_singleton.mp he
      have h:=rightOrdinary
      simp only [DLDS.Compression.MixedEliminationContraction.ordinaryHypothesisEdge,Bool.and_eq_true,beq_iff_eq] at h
      exact h.1.1.1)
  have ordinary : (l::rest).all (DLDS.Compression.MixedEliminationContraction.ordinaryHypothesisEdge s.graph u)=true := by
    rw [← leftOut]; exact List.all_eq_true.mpr leftOrdinary
  have fanB : (u.COLLAPSED || rest.isEmpty)=true := by rcases fan with h|h <;> simp [h]
  simp [mdeExtended,pair.2.2.1,pair.2.2.2.1,pair.2.2.2.2,positive,pure.1,pure.2,
    fresh,leftOut,rightOut,fanB,ordinary,rightOrdinary,unanchored,leftArrival,rightArrival]
  simp only [List.all_eq_true,Bool.and_eq_true,beq_iff_eq,List.contains_iff_mem,decide_eq_true_eq] at leftArrival rightArrival
  have positiveV : v.LEVEL≠0 := by omega
  rcases fan with h|h <;> simp_all

end DLDS.Compression.Ancestry.Uniform

namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mde_action_available {k s u v rest} (frame : Frame k s) (anchors : Anchored s.graph)
    (head : pending .mde s.graph=(u,v)::rest) (finished : pending .mue s.graph=[])
    (fresh : v.COLLAPSED=false) (l r : Deduction) (others : List Deduction)
    (leftOut : DLDS.Compression.MixedEliminationContraction.outgoing s.graph u=l::others)
    (rightOut : DLDS.Compression.MixedEliminationContraction.outgoing s.graph v=[r])
    (fan : u.COLLAPSED=true ∨ others=[])
    (leftOrdinary : ∀ e∈DLDS.Compression.MixedEliminationContraction.outgoing s.graph u,DLDS.Compression.MixedEliminationContraction.ordinaryHypothesisEdge s.graph u e=true)
    (rightOrdinary : DLDS.Compression.MixedEliminationContraction.ordinaryHypothesisEdge s.graph v r=true) :
    ∃ a,action .mde s u v=some a := by
  have member : (u,v)∈pending .mde s.graph := by rw [head]; simp
  have available := extended_available frame anchors member finished fresh l r others leftOut rightOut fan leftOrdinary rightOrdinary
  have pair := pending_pair .mde s.graph u v member
  have ready : ∃ name z,next .mde s u v=some (name,z) := by
    cases prior : DLDS.Compression.MixedEliminationContraction.applyPair s.graph u v with
    | none => exact ⟨"MDE-exhausted-or-fan+retained-addresses",mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r),
        by simp [next,DLDS.Compression.SharingFamily.next,prior,available]⟩
    | some result =>
      rcases result with ⟨tag,d⟩
      exact ⟨reprStr tag++"+retained-addresses",mdeState s u v d,by simp [next,DLDS.Compression.SharingFamily.next,prior]⟩
  obtain ⟨name,z,ready⟩ := ready
  obtain ⟨a,ha,_⟩ := action_exists_of_next .mde s u v pair.2.1 name z ready
  exact ⟨a,ha⟩

end DLDS.Compression.Ancestry.AncestrySchedule
