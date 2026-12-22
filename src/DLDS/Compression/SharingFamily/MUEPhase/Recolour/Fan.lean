import DLDS.Compression.SharingFamily.MUEPhase.Recolour.Words
import DLDS.Compression.SharingFamily.Uniform.Cone
import DLDS.Compression.SharingFamily.Uniform.Frontier

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

theorem collapse_above_unique {d target u v change}
    (mapping : CollapseMap d target u v (DLDS.Compression.Contraction.replacement u v) (location u v) change)
    (same : u.LEVEL=v.LEVEL) (before : AboveUnique d u.LEVEL) : AboveUnique target u.LEVEL := by
  intro e he f hf above starts
  obtain ⟨a,ha,rfl⟩ := mapping.edges e he
  obtain ⟨b,hb,rfl⟩ := mapping.edges f hf
  rw [mapping.start,DLDS.Compression.Fan.location_level u v same] at above
  rw [mapping.start,mapping.start] at starts
  have level := congrArg Vertex.LEVEL starts
  simp only [DLDS.Compression.Fan.location_level u v same] at level
  have af := location_above u v a.START same (by omega)
  have bf := location_above u v b.START same (by omega)
  exact congrArg change (before a ha b hb above (by simpa only [af,bf] using starts))

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_above_unique {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) : AboveUnique s.graph u.LEVEL := by
  have frame := trace_frame trace (initial_frame k)
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  intro e he f hf above starts
  have listed := (frame.incidence.attached e he).1
  have fresh := mue_above_fresh trace u v member e.START listed above
  exact (mue_trace_ports trace (initial_ports k) e.START listed fresh).2 e he f hf rfl starts.symm

theorem mue_fan_above_unique {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Fan.Plan)
    (matched : DLDS.Compression.Fan.plan s u v=.ok p) : AboveUnique (DLDS.Compression.Fan.applyPlan s u v p).graph u.LEVEL := by
  have pair := DLDS.Compression.Fan.plan_pair s u v p matched
  exact collapse_above_unique (fan_collapse s u v p (DLDS.Compression.Fan.plan_checks s u v p matched).1 pair.2 matched)
    pair.1 (mue_above_unique trace head)


end DLDS.Compression.Ancestry.AncestrySchedule
