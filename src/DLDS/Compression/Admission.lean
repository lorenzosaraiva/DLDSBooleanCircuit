import DLDS.Flow.Validity.TreeGraphValidity
import DLDS.Compression.DistinctUses.Driver
import DLDS.Compression.ContractionScan.FixedRows
 

open DLDS.Flow DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Compression.Admission

/-- Check one proposed contraction against the graph and the requested conclusion. -/
def checkAction (goal : Formula) {s : State} (a : Adaptive.Action s) :
    Except (Reason × String) (Adaptive.Action s) :=
  if validB (Output.exportState a.next).graph then
    if goalCheck goal a.next then .ok a else .error (.goalFailed,a.name)
  else .error (.gateFailed,a.name)

def trial (goal : Formula) (phase : Phase) (s : State) (u v : Vertex) :
    Except (Reason × String) (DLDS.Compression.Adaptive.Action s) :=
  match DLDS.Compression.EmptyRoute.action phase s u v with
  | none => .error (.noRule,noRuleMessage phase s u v)
  | some a => checkAction goal a

theorem trial_checks (goal : Formula) (phase : Phase) (s : State) (u v : Vertex)
    (a : DLDS.Compression.Adaptive.Action s) (h : trial goal phase s u v = .ok a) :
    validB (Output.exportState a.next).graph = true ∧ goalCheck goal a.next = true := by
  simp only [trial,checkAction] at h
  split at h
  · contradiction
  · split at h
    · split at h
      · cases h; exact ⟨by assumption,by assumption⟩
      · contradiction
    · contradiction


/-- Execute the two phases in their prescribed order, retaining the events and skips of both. -/
def runPhases (firstPhase secondPhase : State → Result) (s : State) : Result :=
  let first := firstPhase s
  let second := secondPhase first.state
  ⟨second.state,first.events ++ second.events,first.skipped ++ second.skipped⟩


end DLDS.Compression.Admission
