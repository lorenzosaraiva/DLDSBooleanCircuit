import DLDS.Compression.Rules.FirstStepRule
import DLDS.Flow.MixedDomain.Structural

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Compression.Fusion DLDS.Flow
open DLDS.Compression.CoherentQuotient (Presented)
open DLDS.Flow.Fusion (matched_pair matched_boundary)
namespace DLDS.Compression.SharingFamily.Preservation

theorem common_target (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan d u v=.ok p) (common : p.edgeCase=true) :
    (p.leftOutgoing.headD p.rightOutgoing).END=p.rightOutgoing.END ∧
    ∀ e∈p.leftOutgoing,e.END=p.rightOutgoing.END := by
  have all := (matched_boundary d u v p matched).edgeCase.symm.trans common
  have each : ∀ e∈p.leftOutgoing,e.END=p.rightOutgoing.END := by
    simpa only [List.all_eq_true,beq_iff_eq] using all
  refine ⟨?_,each⟩
  cases hx : p.leftOutgoing with
  | nil => rfl
  | cons e es => exact each e (by simp [hx])

theorem mapped_edge (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan d u v=.ok p)
    (e : Deduction) (member : e∈d.EDGES) :
    transportDeduction u v p e∈(DLDS.Compression.Contraction.rewrite d u v p).EDGES := by
  have bd := matched_boundary d u v p matched
  have ne := (matched_pair d u v p matched).1
  cases mode : p.edgeCase
  · exact DLDS.Flow.Fusion.mapped_edge_member d u v p mode ne bd.outgoingLeft bd.outgoingRight e member
  · have targets := common_target d u v p matched mode
    have target : (p.leftOutgoing.head?.getD p.rightOutgoing).END=p.rightOutgoing.END := by simpa using targets.1
    simp only [DLDS.Compression.Contraction.rewrite,mode,ite_true,List.mem_eraseDups,List.mem_map,List.mem_append]
    by_cases hu : e.START=u
    · have use : e∈p.leftOutgoing := by rw [bd.outgoingLeft]; simp [_root_.DLDS.Compression.MixedEliminationContraction.outgoing,member,hu]
      refine ⟨edge (DLDS.Compression.Contraction.replacement u v) (p.leftOutgoing.headD p.rightOutgoing).END 0 [],Or.inr (by simp),?_⟩
      simp [transportDeduction,transportUse,mode,hu,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,location,
        _root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,target,targets.2 e use]
    · by_cases hv : e.START=v
      · have h : e∈_root_.DLDS.Compression.MixedEliminationContraction.outgoing d v := by simp [_root_.DLDS.Compression.MixedEliminationContraction.outgoing,member,hv]
        have eq : e=p.rightOutgoing := by simpa [bd.outgoingRight] using h
        have source : p.rightOutgoing.START=v := eq ▸ hv
        refine ⟨edge (DLDS.Compression.Contraction.replacement u v) (p.leftOutgoing.headD p.rightOutgoing).END 0 [],Or.inr (by simp),?_⟩
        simp [transportDeduction,transportUse,mode,eq,source,ne.symm,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,location,
          _root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,target]
      · refine ⟨e,Or.inl (by simp [member,hu,hv]),?_⟩
        simp [transportDeduction,transportUse,mode,hu,hv,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,location]

theorem edge_preimage (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan d u v=.ok p)
    (e : Deduction) (member : e∈(DLDS.Compression.Contraction.rewrite d u v p).EDGES) :
    ∃prior∈d.EDGES,transportDeduction u v p prior=e := by
  cases mode : p.edgeCase
  · exact DLDS.Flow.Fusion.edge_preimage d u v p matched mode e member
  · have bd := matched_boundary d u v p matched
    have ne := (matched_pair d u v p matched).1
    have r := DLDS.Compression.FirstStep.outgoing_source d v p.rightOutgoing bd.outgoingRight
    have target := (common_target d u v p matched mode).1
    have target' : (p.leftOutgoing.head?.getD p.rightOutgoing).END=p.rightOutgoing.END := by simpa using target
    simp only [DLDS.Compression.Contraction.rewrite,mode,ite_true,List.mem_eraseDups,List.mem_map,List.mem_append] at member
    obtain ⟨raw,kept|added,rfl⟩ := member
    · have h := List.mem_filter.mp kept
      have nots : raw.START≠u ∧ raw.START≠v := by simpa using h.2
      exact ⟨raw,h.1,by simp [transportDeduction,transportUse,mode,nots.1,nots.2,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,location]⟩
    · have eq : raw=edge (DLDS.Compression.Contraction.replacement u v) (p.leftOutgoing.headD p.rightOutgoing).END 0 [] := by simpa using added
      subst raw
      refine ⟨p.rightOutgoing,r.1,?_⟩
      simp [transportDeduction,transportUse,mode,r.2,ne.symm,target',_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint]

theorem mapped_use_member (d : Graph) (u v x : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan d u v=.ok p)
    (input : Use Vertex) (member : input.edge id x∈Graph.neighborhood.incoming x d) :
    (transportUse u v p input).edge id (location u v x)∈
      Graph.neighborhood.incoming (location u v x) (DLDS.Compression.Contraction.rewrite d u v p) := by
  have present:=mapped_edge d u v p matched _ (mem_incoming_mem_edges x d member)
  rw [DLDS.Flow.Routes.incoming_eq_filter]
  exact List.mem_filter.mpr ⟨present,by simp [Use.edge]⟩


end DLDS.Compression.SharingFamily.Preservation
