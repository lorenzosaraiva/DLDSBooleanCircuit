import DLDS.NonHamiltonicity.RulesAlone.ScanInvariant

/-!
Each applicable rule preserves the first phase invariant and hence the nonempty root row. The
classification of rule names covers every action selected in this phase.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open Compression Compression.Fusion Compression.Ancestry Compression.SharingFamily
open Compression.Ancestry.Uniform Compression.HorizontalCompressionInput
open Compression.MixedEliminationContraction NonHamiltonicity.GraphProof
open Flow Flow.Semantic Flow.Routes

variable {t : ProofTree} {n k : Nat} {s : State} {u v : Vertex} {a : Adaptive.Action s}
  {g h : Graph} {b : Shift g h}

def PreservesInvariant (tag : String) : Prop :=
  ∀ (t : ProofTree) (n k : Nat), Scheme t n k → Indexed n k (ndTreeToGraph t) →
  ∀ (s : State) (u v : Vertex) (a : Adaptive.Action s),
    (u,v) ∈ pending .mue s.graph → rulesStep .mue s u v = .ok a → Tagged tag a.name →
    FreshAbove s.graph u.LEVEL → LowEnough n s.graph u →
    (Core n u.FORMULA → FirstTwo s.graph u v) → ScanInvariant t n k s →
    ScanInvariant t n k a.next ∧ Live t a.next

theorem ScanInvariant.replay (state : ScanInvariant t n k s) : Replay t s :=
  ⟨state.past,⟨state.addresses.choose⟩⟩

theorem preserve (tag : String) : PreservesInvariant tag := by
  intro t n k sc index s u v a mem act _ high low first old
  have now := old.move sc index mem act high low first
  exact ⟨now,now.replay.live sc.1⟩

theorem tag_mue (src : GeneratedFamily t) (past : Reach t s) (hp : (u,v) ∈ pending .mue s.graph)
    (ha : rulesStep .mue s u v = .ok a) : TaggedAction a.name := by
  cases hit : EmptyRoute.action .mue s u v with
  | some b =>
    have eq : b = a := by simpa [rulesStep,hit,Option.orElse,Option.elim] using ha
    subst b
    obtain ⟨hu,hv⟩ := no_mue_hypothesis src past hp
    exact original_tag hu hv hit
  | none => exact ⟨"separate-use",by decide,.inl (fallback_name ha hit)⟩

theorem keep_R0EE : PreservesInvariant "R0EE" := preserve _

theorem keep_R0IE : PreservesInvariant "R0IE" := preserve _

theorem keep_R0EI : PreservesInvariant "R0EI" := preserve _

theorem keep_R0II : PreservesInvariant "R0II" := preserve _

theorem keep_R1XE : PreservesInvariant "R1XE" := preserve _

theorem keep_R1XI : PreservesInvariant "R1XI" := preserve _

theorem keep_Re2EE : PreservesInvariant "Re2EE" := preserve _

theorem keep_Rv2EE : PreservesInvariant "Rv2EE" := preserve _

theorem keep_Re2IE : PreservesInvariant "Re2IE" := preserve _

theorem keep_Rv2IE : PreservesInvariant "Rv2IE" := preserve _

theorem keep_Re2EI : PreservesInvariant "Re2EI" := preserve _

theorem keep_Rv2EI : PreservesInvariant "Rv2EI" := preserve _

theorem keep_Re2II : PreservesInvariant "Re2II" := preserve _

theorem keep_Rv2II : PreservesInvariant "Rv2II" := preserve _

theorem keep_Re3XE : PreservesInvariant "Re3XE" := preserve _

theorem keep_Rv3XE : PreservesInvariant "Rv3XE" := preserve _

theorem keep_Re3XI : PreservesInvariant "Re3XI" := preserve _

theorem keep_Rv3XI : PreservesInvariant "Rv3XI" := preserve _

theorem keep_separate_use : PreservesInvariant "separate-use" := preserve _

theorem keep_joint_common_lambda : PreservesInvariant "joint-common-lambda" := preserve _

theorem all_rules_preserve : ∀ key ∈ ruleNames, PreservesInvariant key := by
  intro key h
  simp only [ruleNames,List.mem_cons,List.not_mem_nil,or_false] at h
  rcases h with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl
  · exact keep_R0EE
  · exact keep_R0IE
  · exact keep_R0EI
  · exact keep_R0II
  · exact keep_R1XE
  · exact keep_R1XI
  · exact keep_Re2EE
  · exact keep_Rv2EE
  · exact keep_Re2IE
  · exact keep_Rv2IE
  · exact keep_Re2EI
  · exact keep_Rv2EI
  · exact keep_Re2II
  · exact keep_Rv2II
  · exact keep_Re3XE
  · exact keep_Rv3XE
  · exact keep_Re3XI
  · exact keep_Rv3XI
  · exact keep_joint_common_lambda
  · exact keep_separate_use

end DLDS.NonHamiltonicity.RulesAlone
