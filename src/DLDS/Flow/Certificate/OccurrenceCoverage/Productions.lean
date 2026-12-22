import DLDS.Flow.Certificate.OccurrenceCoverage.Ownership

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.ProductionFlow DLDS.Compression.HorizontalCompressionInput
open DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow.AuthorizedPlacement DLDS.Size.CrossCertificate DLDS.Flow.CertificatePlacement DLDS.Flow.Certificate
namespace DLDS.Flow.OccurrenceCoverage
inductive Written (s : State) : State → Vertex → Vertex → Prop where
  | deduction (p : DLDS.Compression.Contraction.Plan) : Written s (DLDS.Compression.Ancestry.deduction s u v p) u v
  | joint (p : DLDS.Compression.Fan.Plan) (e : Deduction) : Written s (DLDS.Compression.JointRecolour.apply (DLDS.Compression.Fan.applyPlan s u v p) e) u v
  | source (l r : Deduction) : Written s (mdeState s u v (DLDS.Compression.MixedEliminationContraction.rewrite s.graph u v l r)) u v
theorem joint_writer {s u v z} (chosen : joint s u v = some z) : Written s z u v := by
  simp only [joint,Bind.bind,Option.bind] at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error msg => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption] at chosen
    repeat' first | contradiction | split at chosen | dsimp at chosen
    all_goals cases chosen; exact .joint p _

theorem next_writer {phase s u v name z}
    (chosen : DLDS.Compression.Ancestry.AncestrySchedule.next phase s u v=some (name,z)) : Written s z u v := by
  cases phase with
  | mue =>
    simp only [DLDS.Compression.Ancestry.AncestrySchedule.next] at chosen
    split at chosen
    · rename_i p hp
      split at chosen
      · cases chosen;exact .deduction p
      · contradiction
    · cases h : joint s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact joint_writer h
  | mde =>
    obtain ⟨l,r,model⟩ := DLDS.Compression.Ancestry.Existence.next_model s u v name z chosen
    rw [model.1]
    exact .source l r

theorem action_writer {phase s u v} {a : DLDS.Compression.Adaptive.Action s} (chosen : DLDS.Compression.Ancestry.AncestrySchedule.action phase s u v=some a) : Written s a.next u v := by
  unfold DLDS.Compression.Ancestry.AncestrySchedule.action at chosen
  cases h : DLDS.Compression.Ancestry.AncestrySchedule.next phase s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact next_writer h
    · contradiction

theorem contraction_writer {phase s u v} {a : DLDS.Compression.Adaptive.Action s} (chosen : DLDS.Compression.GuardedContraction.action phase s u v=some a) : Written s a.next u v := by
  cases phase with
  | mde => exact action_writer chosen
  | mue =>
    cases matched : DLDS.Compression.Contraction.plan s.graph u v with
    | error msg =>
      simp only [DLDS.Compression.GuardedContraction.action,matched] at chosen
      exact action_writer chosen
    | ok p =>
      simp only [DLDS.Compression.GuardedContraction.action,matched] at chosen
      split at chosen
      · exact action_writer chosen
      · split at chosen
        · cases chosen; exact .deduction p
        · contradiction

theorem empty_writer {phase s u v} {a : DLDS.Compression.Adaptive.Action s} (chosen : DLDS.Compression.EmptyRoute.action phase s u v=some a) : Written s a.next u v := by
  cases h : DLDS.Compression.GuardedContraction.action phase s u v with
  | some b =>
    simp only [DLDS.Compression.EmptyRoute.action,h] at chosen
    cases chosen; exact contraction_writer h
  | none => cases phase with
    | mde => simp [DLDS.Compression.EmptyRoute.action,h] at chosen
    | mue =>
      cases hp : DLDS.Compression.EmptyRoute.plan s.graph u v with
      | error msg => simp [DLDS.Compression.EmptyRoute.action,h,hp] at chosen
      | ok p =>
        simp only [DLDS.Compression.EmptyRoute.action,h,hp] at chosen
        split at chosen
        · cases chosen; exact .deduction p
        · contradiction


def PlainEntry (s : State) (x : Vertex) : Prop :=
  ∃ seeds, (x,.hyp seeds) ∈ s.productionList ∧ Seed.plain ∈ seeds

theorem writer_entries {s z u v} (step : Written s z u v) :
    z.productionList.length=s.productionList.length ∧ ∃ y, MergedNodes s.graph z.graph u v y ∧
    ∀ x, PlainEntry s x → PlainEntry z (_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint u v y x) := by
  constructor
  · cases step <;> simp [DLDS.Compression.Ancestry.deduction,DLDS.Compression.JointRecolour.apply,DLDS.Compression.Fan.applyPlan,mdeState,DLDS.Compression.SharingActions.mdeProductions]
  cases step with
  | deduction p =>
    refine ⟨_,deduction_nodes_model s u v p,?_⟩
    rintro x ⟨ss,m,_⟩
    exact ⟨_,List.mem_map.mpr ⟨_,m,rfl⟩,List.mem_cons_self⟩
  | joint p e =>
    refine ⟨_,⟨rfl,(fan_nodes_model s u v p).numbers,rfl,rfl⟩,?_⟩
    rintro x ⟨ss,m,_⟩
    refine ⟨_,List.mem_map.mpr ⟨_,List.mem_map.mpr ⟨_,m,rfl⟩,rfl⟩,List.mem_cons_self⟩
  | source l r =>
    refine ⟨_,mde_nodes_model s u v l r,?_⟩
    rintro x ⟨ss,m,_⟩
    exact ⟨_,List.mem_map.mpr ⟨_,m,rfl⟩,List.mem_cons_self⟩

structure InputEntries (t : DLDS.NaturalDeduction.Tree) (s : State) : Prop where
  owners : Ownership t s.graph
  count : s.productionList.length=(ports t).length
  leaves : ∀ p, (treeSpec t).rule p=.hyp [.plain] → PlainEntry s (owner t s p)

theorem initial_entries (t : DLDS.NaturalDeduction.Tree) : InputEntries t (DLDS.Compression.initial t) := by
  refine ⟨initial_ownership t, List.length_map ..,?_⟩
  intro p leaf
  rw [initial_owner]
  refine ⟨[.plain], List.mem_map.mpr ⟨p,ports_complete t p,?_⟩,List.mem_cons_self⟩
  simp [leaf, Rule.map, Seed.map]


end DLDS.Flow.OccurrenceCoverage
