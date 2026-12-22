import DLDS.Compression.Driver.IndexedScheduler
import DLDS.Compression.SharingFamily.DependencyCoherence
import DLDS.Flow.MixedDomain.Definition
import DLDS.Flow.MixedDomain.Transport

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Flow.GridCertificateSoundness DLDS.Compression.HorizontalCompressionInput
open DLDS.Compression.CoherentQuotient (Presented pair_mem)
namespace DLDS.Flow

theorem shape_combinedRoutes (d : Graph) (v : Vertex) :
    (nodeElimShapeWideB d v || nodeIntroShapeB d v || DLDS.Flow.OnGraph.multiIntroShapeB d v ||
      (v.HYPOTHESIS && derivedShapeB d v)) = derivedShapeB d v := by
  cases h : v.HYPOTHESIS <;>
    simp [nodeElimShapeWideB,nodeIntroShapeB,DLDS.Flow.OnGraph.multiIntroShapeB,derivedShapeB,h]
  cases form : v.FORMULA <;> cases inc : Graph.neighborhood.incoming v d with
  | nil => simp
  | cons e es =>
    cases es <;> apply Bool.eq_iff_iff.mpr <;>
      simp [Bool.or_eq_true,Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq]

theorem domain_of_presented (d : Graph) (xs : ProductionEntries)
    (levels : _root_.DLDS.Flow.UnitLevels d)
    (attached : ∀ e∈d.EDGES, e.START∈d.NODES ∧ e.END∈d.NODES)
    (presented : Presented d xs)
    (auth : ∀ e∈xs, authorizedB d e.1 e.2=true) : _root_.DLDS.Flow.WellFormed d := by
  unfold _root_.DLDS.Flow.WellFormed _root_.DLDS.Flow.wellFormedB
  simp only [shape_combinedRoutes]
  simp only [Bool.and_eq_true,List.all_eq_true,beq_iff_eq,List.contains_iff_mem]
  refine ⟨⟨levels,attached⟩,?_⟩
  intro v hv
  split
  · rename_i active
    have active' := active
    simp only [Bool.and_eq_true] at active'
    have inc : Graph.neighborhood.incoming v d≠[] := by simpa using active'.1
    obtain ⟨e,he⟩ := List.exists_mem_of_ne_nil _ inc
    have ep : e∈d.EDGES ∧ e.END=v := by simpa [incoming_eq_filter] using he
    by_cases pairs : (elimPairsAt d v).isEmpty=false
    · have pred := DLDS.Flow.OnGraph.incoming_start_pred d v e he
      have notempty : (predsOf d v).isEmpty=false := by
        exact List.isEmpty_eq_false_iff.mpr (List.ne_nil_of_mem pred)
      simp [derivedShapeB,notempty,pairs]
    · have noPairs : elimPairsAt d v=[] := List.isEmpty_iff.mp (by cases h : (elimPairsAt d v).isEmpty <;> simp_all)
      have introduction : ∀ e∈Graph.neighborhood.incoming v d, ∃ a b : Formula, v.FORMULA=a >> b ∧ e.START.FORMULA=b := by
        intro e he
        have ep : e∈d.EDGES ∧ e.END=v := by simpa [incoming_eq_filter] using he
        obtain ⟨w,p,hp,u,hu,eq⟩ := presented e ep.1
        have endeq : w=v := by have h := congrArg Deduction.END eq; exact h.trans ep.2
        subst w
        have ha := auth (v,p) hp
        have parts : (typedB v p=true ∧ (p.inputs.all fun u => decide (u.edge id v∈Graph.neighborhood.incoming v d))=true) ∧
            (p.seeds.all (seedBoundB d v))=true := by simpa only [authorizedB,Bool.and_eq_true] using ha
        have inputs : ∀ u∈p.inputs, u.edge id v∈Graph.neighborhood.incoming v d := by
          intro u hu; exact of_decide_eq_true (List.all_eq_true.mp parts.1.2 u hu)
        cases p with
        | hyp seeds => simp [Rule.inputs] at hu
        | intro a input seeds =>
          have ui : u=input := by simpa [Rule.inputs] using hu
          subst u
          refine ⟨a,input.port.FORMULA,?_,?_⟩
          · simpa [typedB] using parts.1.1
          · exact (congrArg (fun e => e.START.FORMULA) eq).symm
        | elim m n seeds =>
          have typed : m.port.FORMULA=n.port.FORMULA >> v.FORMULA := by
            simpa [typedB] using parts.1.1
          have member := pair_mem d v m n (inputs m (by simp [Rule.inputs])) (inputs n (by simp [Rule.inputs])) typed
          simp [noPairs] at member
      obtain ⟨a,b,form,_⟩ := introduction e he
      have starts : ∀ e∈Graph.neighborhood.incoming v d, e.START.FORMULA=b := by
        intro e he
        obtain ⟨a',b',f,s⟩ := introduction e he
        rw [form] at f
        cases f
        exact s
      cases hi : Graph.neighborhood.incoming v d with
      | nil => exact False.elim (inc hi)
      | cons e es => cases es with
        | nil => simp [derivedShapeB,hi,form,noPairs,starts e (by simp [hi])]
        | cons f fs =>
          have all : (Graph.neighborhood.incoming v d).all (fun e => e.START.FORMULA==b)=true := by
            simpa only [List.all_eq_true,beq_iff_eq] using starts
          simp [derivedShapeB,form,noPairs,hi] at all ⊢
          exact all
  · rfl


namespace Fusion
open DLDS.Compression.Fusion

theorem edge_preimage (d : Graph) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan d u v=.ok p) (separate : p.edgeCase=false)
    (e : Deduction) (member : e∈(DLDS.Compression.Contraction.rewrite d u v p).EDGES) :
    ∃ prior∈d.EDGES,transportDeduction u v p prior=e := by
  have frame := matched_boundary d u v p matched
  have distinct := (matched_pair d u v p matched).1
  simp only [DLDS.Compression.Contraction.rewrite,separate,Bool.false_eq_true,ite_false,
    List.mem_eraseDups,List.mem_map,List.mem_append] at member
  obtain ⟨raw,kept|fromLeft|fromRight,rfl⟩ := member
  · have hs := List.mem_filter.mp kept
    have notSelected : raw.START≠u ∧ raw.START≠v := by simpa using hs.2
    refine ⟨raw,hs.1,?_⟩
    simp [transportDeduction,transportUse,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,separate,
      notSelected.1,notSelected.2,location]
  · obtain ⟨prior,ho,rfl⟩ := fromLeft
    rw [frame.outgoingLeft] at ho
    have hs := List.mem_filter.mp ho
    have source : prior.START=u := by simpa using hs.2
    refine ⟨prior,hs.1,?_⟩
    simp [transportDeduction,transportUse,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,separate,source,
      location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,DLDS.Compression.Contraction.replacement]
  · have same : raw=edge (DLDS.Compression.Contraction.replacement u v) p.rightOutgoing.END
        p.rightColour p.rightOutgoing.DEPENDENCY := by simpa using fromRight
    subst raw
    have hr : p.rightOutgoing∈_root_.DLDS.Compression.MixedEliminationContraction.outgoing d v := by rw [frame.outgoingRight]; simp
    have hs := List.mem_filter.mp hr
    have source : p.rightOutgoing.START=v := by simpa using hs.2
    refine ⟨p.rightOutgoing,hs.1,?_⟩
    simp [transportDeduction,transportUse,_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction,separate,source,Ne.symm distinct,
      location,_root_.DLDS.Compression.MixedEliminationContraction.replaceEndpoint,DLDS.Compression.Contraction.replacement]

theorem transport_inputs (d : Graph) (u v x : Vertex) (p : DLDS.Compression.Contraction.Plan) (q : Production) :
    (transportProduction d u v p (x,q)).inputs=q.inputs.map (transportUse u v p) := by
  cases q <;> rfl


end Fusion
end DLDS.Flow
