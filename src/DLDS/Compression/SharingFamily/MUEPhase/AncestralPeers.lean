import DLDS.Compression.SharingFamily.MUEPhase.BodyTypes
import DLDS.Compression.SharingFamily.Uniform.ConeLive
import DLDS.Compression.SharingFamily.Uniform.Frontier
import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.IntroductionTrace

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Compression.SharingFamily
namespace DLDS.Compression.Ancestry.Uniform

def FreshAncestralPeers (d : Graph) : Prop := ∀a∈d.PATHS,a.END.COLLAPSED=false →
  ∃x∈d.NODES,x≠a.END ∧ x.LEVEL=a.END.LEVEL ∧ x.FORMULA=a.END.FORMULA

theorem initial_ancestral_peers (k : Nat) : FreshAncestralPeers (initial k).graph := by
  intro a member
  contradiction

end DLDS.Compression.Ancestry.Uniform
namespace DLDS.Compression.Ancestry.AncestrySchedule
open DLDS.Compression.Ancestry.Uniform

theorem mue_input_peer {k s u v rest} (trace : Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (e : Deduction) (he : e∈s.graph.EDGES)
    (target : e.END=u ∨ e.END=v) :
    ∃f∈s.graph.EDGES,(f.END=u ∨ f.END=v) ∧ f.END≠e.END ∧
      f.START≠e.START ∧ f.START.LEVEL=e.START.LEVEL ∧ f.START.FORMULA=e.START.FORMULA := by
  have member : (u,v)∈pending .mue s.graph := by rw [head]; simp
  have pair := pending_pair .mue s.graph u v member
  have frame := trace_frame trace (initial_frame k)
  obtain ⟨other,which,ne,sameLevel,sameFormula⟩ : ∃other,(other=u ∨ other=v) ∧ other≠e.END ∧
      other.LEVEL=e.END.LEVEL ∧ other.FORMULA=e.END.FORMULA := by
    rcases target with left|right
    · exact ⟨v,Or.inr rfl,by rw [left]; exact Ne.symm pair.2.2.1,by rw [left]; exact pair.2.2.2.1.symm,
        by rw [left]; exact pair.2.2.2.2.symm⟩
    · exact ⟨u,Or.inl rfl,by rw [right]; exact pair.2.2.1,by rw [right]; exact pair.2.2.2.1,
        by rw [right]; exact pair.2.2.2.2⟩
  have listed : other∈s.graph.NODES := which.elim (fun h=>h ▸ pair.1) (fun h=>h ▸ pair.2.1)
  have covered := (mue_trace_covered trace (initial_covered k).1 (initial_covered k).2).1
  obtain ⟨q,hq⟩ := covered_selected frame covered other listed
  obtain ⟨x,p,hp,input,hi,eq⟩ := frame.incidence.presented e he
  have ending : x=e.END := congrArg Deduction.END eq
  subst x
  have isolated := mue_trace_intro_levels trace (initial_intro_levels k)
  have types := mue_body_types trace
  obtain ⟨a,ha,pa⟩ := types e.END p hp (pending_not_intro isolated member e.END target p hp)
  obtain ⟨b,hb,qb⟩ := types other q hq.1 (pending_not_intro isolated member other which q hq.1)
  have schema : b=a := body_schema_injective (hb.symm.trans (sameFormula.trans ha))
  have formulas : q.inputs.map (fun i=>i.port.FORMULA)=p.inputs.map (fun i=>i.port.FORMULA) := by
    rw [qb,pa,schema]
  have inFormula : input.port.FORMULA∈q.inputs.map (fun i=>i.port.FORMULA) := by
    rw [formulas]
    exact List.mem_map.mpr ⟨input,hi,rfl⟩
  obtain ⟨otherInput,hoi,same⟩ := List.mem_map.mp inFormula
  have edge := selected_edge hq otherInput hoi
  have levelE := frame.levels e he
  have levelF := frame.levels (otherInput.edge id other) edge
  have above : u.LEVEL<e.START.LEVEL := by rcases target with h|h <;> rw [h] at levelE <;> omega
  have fresh := mue_above_fresh trace u v member e.START (frame.incidence.attached e he).1 above
  have sourceEq : input.port=e.START := congrArg Deduction.START eq
  have distinct : (otherInput.edge id other).START≠e.START := by
    intro sameSource
    have equal := (mue_trace_ports trace (initial_ports k) e.START (frame.incidence.attached e he).1 fresh).2
      e he (otherInput.edge id other) edge rfl sameSource
    exact ne (congrArg Deduction.END equal).symm
  exact ⟨otherInput.edge id other,edge,which,ne,distinct,by change otherInput.port.LEVEL=e.START.LEVEL; change otherInput.port.LEVEL=other.LEVEL+1 at levelF; omega,
    same.trans (congrArg Vertex.FORMULA sourceEq)⟩

end DLDS.Compression.Ancestry.AncestrySchedule
