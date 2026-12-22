import DLDS.Size.Limits.WitnessSize.Sharing
import DLDS.Size.Limits.WitnessSize.StoredSequents

 

section
namespace DLDS.Size.CertificateSize
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.Certificate DLDS.Compression.HorizontalCompressionInput

open DLDS.Flow.OnGraph


theorem pair_mem {g v u t} : (u,t)∈elimPairsAt g v ↔ u∈predsOf g v ∧ t∈predsOf g v ∧ u.FORMULA=(t.FORMULA >> v.FORMULA) := by
  simp [elimPairsAt,List.mem_flatMap,List.mem_filterMap];grind


end DLDS.Size.CertificateSize

end
section
namespace SoundCertificate
set_option cbv.warning false
end SoundCertificate

end
section
namespace DLDS.NonHamiltonicity.GraphProof.WitnessSize
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.FlowBranchingGridBridge DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.Flow.Certificate
open DLDS.Encoding.StoredPayload DLDS.Flow.OnGraph DLDS.Compression.HorizontalCompressionInput DLDS.Flow.ProductionFlow

theorem justified_step {P Q : Vertex → _root_.DLDS.Flow.Routes.Route → Prop} (rules : ProductionRules P Q)
    {productionList d prior v r} (mem : r ∈ DLDS.Flow.ProductionRows.step productionList d prior v)
    (preceding : ∀ u z, z∈prior u → P u z) : Q v r := by
  obtain ⟨⟨atV,rule⟩,_,hit⟩ := List.mem_flatMap.mp (List.mem_eraseDups.mp mem)
  dsimp only at hit
  split at hit <;> try contradiction
  unfold DLDS.Flow.ProductionRows.contribution at hit
  split at hit <;> try contradiction
  rename_i ready
  simp only [DLDS.Flow.ProductionRows.authorizedB,Bool.and_eq_true,List.all_eq_true,decide_eq_true_eq] at ready
  obtain ⟨⟨typed,inputs⟩,_⟩ := ready
  have pred (u) (hu : u∈rule.inputs) : u.port∈predsOf d v := DLDS.Flow.OnGraph.incoming_start_pred d v _ (inputs u hu)
  cases rule with
  | hyp seeds =>
    obtain ⟨seed,_,rfl⟩ := List.mem_map.mp hit
    exact rules.source _ _
  | intro a u seeds =>
    obtain ⟨z,hz,next⟩ := List.mem_flatMap.mp hit
    split at next <;> first | contradiction | skip
    obtain ⟨word,_,rfl⟩ := List.mem_map.mp next
    exact rules.intro v u.port z a u.port.FORMULA (beq_iff_eq.mp typed) rfl (preceding _ _ hz) _
  | elim major minor seeds =>
    obtain ⟨rMajor,hm,inner⟩ := List.mem_flatMap.mp hit
    obtain ⟨rMinor,hn,finish⟩ := List.mem_flatMap.mp inner
    split at finish <;> first | contradiction | skip
    split at finish <;> try contradiction
    obtain ⟨word,_,rfl⟩ := List.mem_map.mp finish
    exact rules.elim d v major.port minor.port
      (DLDS.Size.CertificateSize.pair_mem.mpr ⟨pred _ (by simp [Rule.inputs]),pred _ (by simp [Rule.inputs]),beq_iff_eq.mp typed⟩)
      _ _ (preceding _ _ hn) (preceding _ _ hm) _

theorem justified_schedule (d : _root_.Graph) (c : _root_.DLDS.Flow.Certificate) (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (valid : DLDS.Size.Witness.Justified productionList d c) (k : Nat) :
    ContextProof ((schedule d (bank d c) k).map lineOf) := by
  induction k with
  | zero => exact .nil
  | succ k ih =>
    rw [schedule,List.map_append]
    apply attach_lines ih
    intro l hl
    obtain ⟨⟨v,r⟩,inside,rfl⟩ := List.mem_map.mp hl
    obtain ⟨mem,eq⟩ := List.mem_filter.mp inside
    obtain ⟨listed,route⟩ := bank_mem.mp mem
    have rank : countAbove d v=k := beq_iff_eq.mp eq
    let past (u : Vertex) := if u∈d.NODES ∧ countAbove d u<k then _root_.DLDS.Flow.Certificate.row c u else []
    have inc := valid.2.2.1 v listed route
    change r∈DLDS.Flow.ProductionRows.step productionList d (_root_.DLDS.Flow.Certificate.row c) v at inc
    rw [DLDS.Flow.ProductionRows.step_congr productionList d v (_root_.DLDS.Flow.Certificate.row c) past (by
      intro u pred
      obtain ⟨inD,levels⟩ := DLDS.Flow.predecessor_props d valid.2.1 pred
      have below := countAbove_lt_of_level_succ d inD levels
      simp [past,inD,show countAbove d u<k by omega])] at inc
    apply justified_step (earlier_rules _) inc
    intro u t member
    by_cases ok : u∈d.NODES ∧ countAbove d u<k
    · have actual : t∈_root_.DLDS.Flow.Certificate.row c u := by simpa [past,ok] using member
      exact List.mem_map.mpr ⟨(u,t),scheduled.mpr ⟨bank_mem.mpr ⟨ok.1,actual⟩,ok.2⟩,rfl⟩
    · simp [past,ok] at member

theorem justified_script_bound {d : _root_.Graph} {r : Vertex} (c : _root_.DLDS.Flow.Certificate) (root : RootAt d r)
    (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (pass : DLDS.Size.Witness.check productionList d c=true) :
    ∃ (ls : List Line) (k : Nat), Script ls ∧ ⟨[],r.FORMULA,k⟩∈ls ∧
      ls.length≤1+_root_.DLDS.Size.routeCount c*(5+5*_root_.DLDS.Size.routeCount c) := by
  have valid := (DLDS.Size.Witness.check_iff ..).mp pass
  obtain ⟨nonempty,closed⟩ := valid.2.2.2 r root.1 (List.isEmpty_iff.mpr root.2)
  obtain ⟨route,mem⟩ := List.exists_mem_of_ne_nil _ nonempty
  have empty := (closed route mem).1
  let entries := schedule d (bank d c) (d.NODES.length+1)
  let lines := entries.map lineOf
  have proof : ContextProof lines := justified_schedule d c productionList valid _
  have included : (r,route)∈entries := scheduled.mpr ⟨bank_mem.mpr ⟨root.1,mem⟩,by change countAbove d r<d.NODES.length+1;have := countAbove_le d r;omega⟩
  have wanted : (⟨[],r.FORMULA,0⟩ : Line)∈lines := by
    exact List.mem_map.mpr ⟨(r,route),included,by simp [lineOf,routeLine,empty]⟩
  let F := (lines.map (fun l => formulaWeight l.conclusion)).sum
  have term_le (xs : List Nat) (a : Nat) (member : a∈xs) : a≤xs.sum := by
    induction xs with
    | nil => cases member
    | cons v vs ih => rcases List.mem_cons.mp member with rfl|tail <;> simp only [List.sum_cons] <;> first | omega | exact (ih tail).trans (Nat.le_add_left ..)
  have fits (l : Line) (m : l∈lines) : formulaWeight l.conclusion≤F :=
    term_le _ _ (List.mem_map.mpr ⟨l,m,rfl⟩)
  obtain ⟨t,cp,sz,_⟩ := context_tree proof wanted fits
  refine ⟨listing [] t,t.nodeCount,listing_valid [] t cp.formed (by simp [cp.closed]),?_,?_⟩
  · simpa [treeLine,cp.conclusion] using root_listed [] t
  · have bound : lines.length≤_root_.DLDS.Size.routeCount c := by
      dsimp only [lines,entries];rw [List.length_map,schedule_size]
      exact (List.length_filter_le ..).trans (bank_length ..)
    rw [listing_length]
    exact sz.trans (Nat.add_le_add_left (Nat.mul_le_mul bound (by unfold lineBudget;omega)) 1)

theorem justified_to_deduction {d : _root_.Graph} {r : Vertex} (c : _root_.DLDS.Flow.Certificate) (root : RootAt d r)
    (productionList : DLDS.Flow.ProductionRows.ProductionEntries) (pass : DLDS.Size.Witness.check productionList d c=true) :
    ∃ ss, Deduction ss ∧ ([],r.FORMULA)∈ss ∧ ss.length≤1+_root_.DLDS.Size.routeCount c*(5+5*_root_.DLDS.Size.routeCount c) := by
  obtain ⟨ls,k,h,goal,sz⟩ := justified_script_bound c root productionList pass
  exact ⟨ls.map statement,erase_cost h,List.mem_map_of_mem (f:=statement) goal,by simpa using sz⟩


end DLDS.NonHamiltonicity.GraphProof.WitnessSize

end
section
namespace DLDS.NonHamiltonicity.GraphProof.WitnessSize
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.Certificate

theorem verified_to_deduction {goal p} (pass : DLDS.Size.Witness.verifyGoal goal (DLDS.Encoding.encode p)=true) :
    ∃ ss, Deduction ss ∧ ([],goal)∈ss ∧ ss.length≤1+_root_.DLDS.Size.routeCount p.certificate*(5+5*_root_.DLDS.Size.routeCount p.certificate) := by
  rw [DLDS.Size.Witness.verifyGoal_encode] at pass
  change (_ && _) = true at pass
  simp only [Bool.and_eq_true] at pass
  obtain ⟨v,listed,terminal,eqn⟩ := (DLDS.Flow.Goal.hasRoot_iff ..).mp pass.2
  obtain ⟨ss,ok,hit,len⟩ := justified_to_deduction p.certificate ⟨listed,List.isEmpty_iff.mp terminal⟩ p.productionList pass.1
  exact ⟨ss,ok,eqn ▸ hit,len⟩


end DLDS.NonHamiltonicity.GraphProof.WitnessSize

end
