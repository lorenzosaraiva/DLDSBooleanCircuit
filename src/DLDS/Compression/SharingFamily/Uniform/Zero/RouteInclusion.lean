import DLDS.Compression.SharingFamily.Uniform.Zero.Recolour
import DLDS.Compression.SharingFamily.Uniform.Zero.Simulation

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open DLDS.Compression.SharingFamily.Prefix (originalRoot root_level)
namespace DLDS.Compression.Ancestry.Uniform

theorem zero_fan_away {k} (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (hu : u∈s.graph.NODES) (seeds : DerivedAddresses s)
    (zero : p.channel=0) (freshZero : p.freshUse.COLOUR=0)
    (label : p.label=[] ∨ p.label=p.freshUse.DEPENDENCY) (matched : DLDS.Compression.Fan.plan s u v=.ok p)
    (fuel : Nat) (x : Vertex) (listed : x∈s.graph.NODES) (xu : x≠u) (xv : x≠v) :
    DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel x ⊆
      DLDS.Flow.SeedFirstProduction.evaluate (DLDS.Compression.Fan.applyPlan s u v p).productionList (DLDS.Compression.Fan.applyPlan s u v p).graph fuel (location u v x) := by
  intro r hr
  obtain ⟨out,ho,deps,word⟩ := zero_fan_routes s u v p frame hu seeds zero freshZero label matched fuel x listed r hr
  have same : out=r := by
    apply Prod.ext deps
    rcases word with same|⟨chosen,_,_⟩
    · exact same
    · exact False.elim (chosen.elim xu xv)
  simpa only [same] using ho

theorem zero_joint_away {k} (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan) (z : State)
    (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) (hu : u∈s.graph.NODES) (seeds : DerivedAddresses s)
    (zero : p.channel=0) (freshZero : p.freshUse.COLOUR=0)
    (label : p.label=[] ∨ p.label=p.freshUse.DEPENDENCY) (matched : DLDS.Compression.Fan.plan s u v=.ok p)
    (chosen : DLDS.Compression.SharingFamily.joint s u v=some z)
    (fuel : Nat) (x : Vertex) (listed : x∈s.graph.NODES) (xu : x≠u) (xv : x≠v) :
    DLDS.Flow.SeedFirstProduction.evaluate s.productionList s.graph fuel x ⊆ DLDS.Flow.SeedFirstProduction.evaluate z.productionList z.graph fuel (location u v x) := by
  have before := zero_fan_away s u v p frame hu seeds zero freshZero label matched fuel x listed xu xv
  unfold DLDS.Compression.SharingFamily.joint at chosen
  simp only [matched,Except.toOption,Bind.bind,Option.bind] at chosen
  cases hc : p.common with
  | nil => simp [hc] at chosen
  | cons common rest =>
    simp only [hc] at chosen
    split at chosen
    · contradiction
    · split at chosen
      · cases chosen
        have colour : common.COLOUR=0 := by
          have eq := (DLDS.Compression.Fan.plan_presentation s u v p matched).channel
          simpa [hc,zero] using eq.symm
        intro r hr
        exact zero_recolour_routes (DLDS.Compression.Fan.applyPlan s u v p)
          (_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction u v (DLDS.Compression.Contraction.replacement u v) common)
          colour (fan_realized s u v p frame.realized frame.levels matched)
          (fan_addresses s u v p) fuel (location u v x) (before hr)
      · contradiction

end DLDS.Compression.Ancestry.Uniform
