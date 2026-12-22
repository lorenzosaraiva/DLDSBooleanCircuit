import DLDS.Compression.Driver.IntroductionDispatch

 

open DLDS.Flow.Semantic DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.EmptyRoute
set_option maxHeartbeats 2000000

def subformulas : Formula → List Formula
  | f@(.atom _) => [f]
  | f@(.implication a b) => f :: (subformulas a ++ subformulas b)

def vocabulary (d : Graph) : List Formula :=
  ((d.NODES.map Vertex.FORMULA) ++
    d.EDGES.flatMap (fun e => e.START.FORMULA :: e.END.FORMULA :: e.DEPENDENCY) ++
    d.PATHS.flatMap (fun a => [a.START.FORMULA,a.END.FORMULA])).flatMap subformulas

def rank : Formula → Nat
  | .atom _ => 0
  | .implication a b => max (rank a) (rank b) + 1

def padding : Nat → Formula
  | 0 => .atom "HC_EMPTY_SENTINEL"
  | n+1 => .implication (padding n) (.atom "HC_EMPTY_SENTINEL")

def sentinel (d : Graph) : Formula :=
  padding ((vocabulary d).foldr (fun f n => max (rank f) n) 0 + 1)

theorem rank_padding (n : Nat) : rank (padding n) = n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [padding,rank,ih]

theorem rank_bound (fs : List Formula) (f : Formula) (h : f ∈ fs) :
    rank f ≤ fs.foldr (fun f n => max (rank f) n) 0 := by
  induction fs with
  | nil => simp at h
  | cons g fs ih =>
    rcases List.mem_cons.mp h with rfl | h
    · exact Nat.le_max_left _ _
    · exact (ih h).trans (Nat.le_max_right _ _)

theorem sentinel_fresh (d : Graph) : sentinel d ∉ vocabulary d := by
  intro h
  have bound := rank_bound (vocabulary d) (sentinel d) h
  rw [sentinel,rank_padding] at bound
  omega

def eligible (e : Deduction) : Bool :=
  e.COLOUR == 0 && !e.START.COLLAPSED && !e.START.HYPOTHESIS &&
    e.START.PAST.isEmpty && e.DEPENDENCY.isEmpty

def markEdge (d : Graph) (e : Deduction) : Deduction :=
  if eligible e then { e with DEPENDENCY := [sentinel d] } else e

def mark (d : Graph) : Graph := { d with EDGES := d.EDGES.map (markEdge d) }

def unmark (d : Graph) (e : Deduction) : Deduction :=
  if e.DEPENDENCY == [sentinel d] then { e with DEPENDENCY := [] } else e

theorem unmark_original (d : Graph) (e : Deduction) (h : e ∈ d.EDGES) : unmark d e = e := by
  have absent : e.DEPENDENCY ≠ [sentinel d] := by
    intro eq
    apply sentinel_fresh d
    apply List.mem_flatMap.mpr
    refine ⟨sentinel d, ?_, ?_⟩
    · simp only [List.mem_append,List.mem_flatMap,List.mem_cons] 
      exact Or.inl (Or.inr ⟨e,h,Or.inr (Or.inr (by simp [eq]))⟩)
    · cases sentinel d <;> simp [subformulas]
  simp [unmark,absent]

theorem unmark_mark (d : Graph) (e : Deduction) (h : e ∈ d.EDGES) :
    unmark d (markEdge d e) = e := by
  unfold markEdge
  split
  · rename_i yes
    have empty : e.DEPENDENCY = [] := by
      have := yes
      simp only [eligible,Bool.and_eq_true,List.isEmpty_iff] at this
      exact this.2
    simp only [unmark,BEq.refl,ite_true]
    cases e
    simp_all
  · exact unmark_original d e h

def unmarkPlan (d : Graph) (p : DLDS.Compression.Contraction.Plan) : DLDS.Compression.Contraction.Plan :=
  { p with leftOutgoing := p.leftOutgoing.map (unmark d), rightOutgoing := unmark d p.rightOutgoing }

def plan (d : Graph) (u v : Vertex) : Except String DLDS.Compression.Contraction.Plan :=
  (DLDS.Compression.Contraction.plan (mark d) u v).map (unmarkPlan d)


def action (phase : Phase) (s : State) (u v : Vertex) : Option (DLDS.Compression.Adaptive.Action s) :=
  match DLDS.Compression.GuardedContraction.action phase s u v with
  | some a => some a
  | none => match phase with
    | .mde => none
    | .mue => match plan s.graph u v with
      | .error _ => none
      | .ok p =>
        let next := DLDS.Compression.Ancestry.deduction s u v p
        if smaller : next.graph.NODES.length < s.graph.NODES.length then
          some ⟨u,v,p.ruleName ++ "+empty-label+ancestry-paths",next,smaller⟩
        else none

theorem action_existing (phase : Phase) (s : State) (u v : Vertex) (a : DLDS.Compression.Adaptive.Action s)
    (h : DLDS.Compression.GuardedContraction.action phase s u v = some a) : action phase s u v = some a := by
  simp only [action,h]

end DLDS.Compression.EmptyRoute
