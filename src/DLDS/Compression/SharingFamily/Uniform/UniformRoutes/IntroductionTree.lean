import DLDS.Compression.Export.PastErasureDomain
import DLDS.Compression.Rules.Fusion
import DLDS.Flow.OccurrenceCover.Flow.Tree

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion
open DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
namespace DLDS.Compression.Ancestry.Uniform

def introRule {ι : Type} : Rule ι→Bool
  | .intro .. => true
  | _ => false

theorem introRule_map {ι κ : Type} (f : ι→κ) (q : Rule ι) : introRule (q.map f)=introRule q := by cases q <;> rfl

/-- Every introduction occurrence occupies a level with no other node.
This is a structural property of the original closure spine. -/
def TreeIntroIsolated (t : DLDS.NaturalDeduction.Tree) : Prop :=
  ∀level next (p : Ports t),introRule ((treeSpec t).rule p)=true →
    ∀q : Ports t,(placement t level next q).LEVEL=(placement t level next p).LEVEL → q=p

theorem body_no_intro (k : Nat) : ∀p : Ports (DLDS.Size.SharingFamily.body k),introRule ((treeSpec (DLDS.Size.SharingFamily.body k)).rule p)=false := by
  induction k with
  | zero => intro p; rfl
  | succ k ih =>
    intro p
    cases p with
    | none => rfl
    | some p => cases p with
      | inr q => simpa only [DLDS.Size.SharingFamily.body,treeSpec,introRule_map] using ih q
      | inl q => cases q with
        | none => rfl
        | some q => cases q with
          | inl q => rfl
          | inr q => simpa only [DLDS.Size.SharingFamily.body,treeSpec,introRule_map] using ih q

theorem body_intro_isolated (k : Nat) : TreeIntroIsolated (DLDS.Size.SharingFamily.body k) := by
  intro level next p intro
  rw [body_no_intro k p] at intro
  contradiction

theorem intro_isolated (a b : Formula) (t : DLDS.NaturalDeduction.Tree) (before : TreeIntroIsolated t) : TreeIntroIsolated (.intro a b t) := by
  intro level next p intro q same
  cases p with
  | none =>
    cases q with
    | none => rfl
    | some q =>
      have lower := placement_level_lower t (level+1) (next+1) q
      change (placement t (level+1) (next+1) q).LEVEL=level at same
      omega
  | some p =>
    have prior : introRule ((treeSpec t).rule p)=true := by simpa only [treeSpec,introRule_map] using intro
    cases q with
    | none =>
      have lower := placement_level_lower t (level+1) (next+1) p
      change level=(placement t (level+1) (next+1) p).LEVEL at same
      omega
    | some q => exact congrArg some (before (level+1) (next+1) p prior q same)

theorem closure_intro_isolated (context : List Formula) (t : DLDS.NaturalDeduction.Tree) (before : TreeIntroIsolated t) :
    TreeIntroIsolated (closeOver context t) := by
  induction context with
  | nil => exact before
  | cons a rest ih => exact intro_isolated a _ _ ih

def IntroLevels (s : State) : Prop := ∀entry∈s.productionList,introRule entry.2=true →
  ∀x∈s.graph.NODES,x.LEVEL=entry.1.LEVEL → x=entry.1

theorem tree_intro_levels (t : DLDS.NaturalDeduction.Tree) (isolated : TreeIntroIsolated t) :
    IntroLevels ⟨ndTreeToGraph t,treeProductions t⟩ := by
  intro entry member intro x hx same
  obtain ⟨p,hp,rfl⟩ := List.mem_map.mp member
  have rule : introRule ((treeSpec t).rule p)=true := by simpa only [introRule_map] using intro
  have nodes : x∈(ports t).map (placement t 0 1) := by simpa only [placement_nodes] using hx
  obtain ⟨q,hq,rfl⟩ := List.mem_map.mp nodes
  exact congrArg (placement t 0 1) (isolated 0 1 p rule q same)

theorem intro_levels_transport (s z : State) (f : Vertex→Vertex) (change : Vertex×Production→Production)
    (before : IntroLevels s) (nodes : ∀x∈z.graph.NODES,∃prior∈s.graph.NODES,f prior=x)
    (level : ∀x,(f x).LEVEL=x.LEVEL)
    (productionList : z.productionList=s.productionList.map (fun e=>(f e.1,change e)))
    (kind : ∀e,introRule (change e)=introRule e.2) : IntroLevels z := by
  intro entry member intro x hx same
  rw [productionList] at member
  obtain ⟨e,he,rfl⟩ := List.mem_map.mp member
  obtain ⟨prior,ho,rfl⟩ := nodes x hx
  have priorIntro : introRule e.2=true := by simpa only [kind] using intro
  have priorLevel : prior.LEVEL=e.1.LEVEL := by simpa only [level] using same
  exact congrArg f (before e he priorIntro prior ho priorLevel)

end DLDS.Compression.Ancestry.Uniform
