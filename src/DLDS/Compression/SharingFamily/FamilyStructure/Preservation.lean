import DLDS.Compression.Quotient.Size
import DLDS.Compression.SharingFamily.FamilyStructure.PreservationFan
import DLDS.Compression.SharingFamily.FamilyStructure.RootGeometry
import DLDS.Flow.SeedFirst.Export

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Flow DLDS.Compression.HorizontalCompressionInput
open DLDS.Compression.CoherentQuotient (Presented)
namespace DLDS.Compression.SharingFamily.Preservation
open DLDS.Compression.SharingFamily.Prefix

structure Incidence (s : State) : Prop where
  attached : ∀ e∈s.graph.EDGES,e.START∈s.graph.NODES ∧ e.END∈s.graph.NODES
  presented : Presented s.graph s.productionList
  authorized : DLDS.Compression.SharingActions.authorized s=true


theorem fan_incidence (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (left : u∈s.graph.NODES) (different : u≠v) (form : u.FORMULA=v.FORMULA)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) (before : Incidence s) : Incidence (DLDS.Compression.Fan.applyPlan s u v p) :=
  let frame := DLDS.Compression.Fan.plan_presentation s u v p matched
  ⟨fan_attached s u v p left different frame before.attached,
    fan_presented s u v p different frame before.presented,
    fan_authorized s u v p form left different frame before.authorized⟩

theorem recolour_incidence (s : State) (e : Deduction) (before : Incidence s) :
    Incidence (DLDS.Compression.JointRecolour.apply s e) :=
  ⟨recolour_attached s e before.attached,recolour_presented s e before.presented,
    recolour_authorized s e before.authorized⟩

theorem mde_incidence (s : State) (u v : Vertex) (l r : Deduction)
    (left : u∈s.graph.NODES) (different : u≠v) (form : u.FORMULA=v.FORMULA)
    (before : Incidence s) : Incidence (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)) :=
  ⟨mde_attached s u v l r left different before.attached,
    mde_presented s u v l r before.presented,mde_authorized s u v l r form left different before.authorized⟩

theorem joint_incidence (s : State) (u v : Vertex) (z : State)
    (left : u∈s.graph.NODES) (different : u≠v) (form : u.FORMULA=v.FORMULA)
    (before : Incidence s) (chosen : joint s u v=some z) : Incidence z := by
  simp only [joint,Bind.bind,Option.bind] at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error message => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption] at chosen
    repeat' first | contradiction | split at chosen | dsimp at chosen
    all_goals cases chosen; exact recolour_incidence _ _ (fan_incidence s u v p left different form hp before)

theorem prior_mde_incidence (s : State) (u v : Vertex) (tag : DLDS.Compression.MdeTranscription.Rule) (d : Graph)
    (left : u∈s.graph.NODES) (different : u≠v) (form : u.FORMULA=v.FORMULA)
    (before : Incidence s) (chosen : DLDS.Compression.MixedEliminationContraction.applyPair s.graph u v=some (tag,d)) :
    Incidence (mdeState s u v d) := by
  unfold DLDS.Compression.MixedEliminationContraction.applyPair at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals cases chosen; exact mde_incidence s u v _ _ left different form before

theorem extended_incidence (s : State) (u v : Vertex) (z : State)
    (left : u∈s.graph.NODES) (different : u≠v) (form : u.FORMULA=v.FORMULA)
    (before : Incidence s) (chosen : mdeExtended s u v=some z) : Incidence z := by
  unfold mdeExtended at chosen
  repeat' first | contradiction | split at chosen | dsimp at chosen
  all_goals cases chosen; exact mde_incidence s u v _ _ left different form before


theorem initial_incidence (k : Nat) : Incidence (initial k) := by
  refine ⟨encodeNDTreeAt_edges_attached _ _ _,DLDS.Compression.CoherentQuotient.tree_presented _,?_⟩
  apply List.all_eq_true.mpr
  intro e he
  obtain ⟨q,hq,rfl⟩ := List.mem_map.mp he
  apply and_true.mpr
  refine ⟨?_,tree_authorized _ (DLDS.Size.SharingFamily.closed_formed k) q⟩
  apply List.contains_iff_mem.mpr
  change placement _ 0 1 q∈(encodeNDTreeAt (DLDS.Size.SharingFamily.tree k) 0 1).nodes
  rw [← placement_nodes]
  exact List.mem_map.mpr ⟨q,hq,rfl⟩


end DLDS.Compression.SharingFamily.Preservation

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Flow DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Compression.SharingFamily.Preservation
open DLDS.Compression.SharingFamily.Prefix


theorem tree_seedless (t : DLDS.NaturalDeduction.Tree) : DLDS.Flow.SeedFirstProduction.Seedless (treeProductions t) := by
  intro e he
  obtain ⟨q,hq,rfl⟩ := List.mem_map.mp he
  have plain := DLDS.Compression.CoherentQuotient.plain_map (placement t 0 1) _ (DLDS.Compression.CoherentQuotient.tree_plain t q)
  change DLDS.Flow.SeedFirstProduction.NoDerived (((treeSpec t).rule q).map (placement t 0 1))
  generalize hp : ((treeSpec t).rule q).map (placement t 0 1)=prod at plain ⊢
  cases prod <;> simp_all [DLDS.Flow.SeedFirstProduction.NoDerived,DLDS.Compression.CoherentQuotient.PlainRules]

theorem initial_live (k : Nat) :
    DLDS.Flow.SeedFirstProduction.evaluate (initial k).productionList (initial k).graph
      (stdFuel (initial k).graph) (originalRoot k)≠[] := by
  simp only [initial]
  rw [DLDS.Flow.SeedFirstProduction.evaluate_seedless _ (tree_seedless _) ]
  have valid := DLDS.Flow.ProductionRows.tree_valid (DLDS.Size.SharingFamily.tree k) (DLDS.Size.SharingFamily.closed_formed k) (DLDS.Size.SharingFamily.closed k)
  have h : Reached k .mue (initial k) := .mue (.refl _)
  exact ((DLDS.Flow.Kernel.rootsB_iff _ _).mp valid.2.2 _ (reached_root h).1
    (by simpa [initial] using congrArg List.isEmpty (reached_root h).2.1)).1


end DLDS.Compression.SharingFamily.Preservation

end
