import DLDS.Compression.Driver.CombinedRoutesScan

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily
open DLDS.Compression.SharingFamily.Prefix (originalRoot root_level root_formula)
namespace DLDS.Compression.Output

theorem execute_frame (k : Nat) : DLDS.Compression.Ancestry.AncestrySchedule.Frame k (execute k).state :=
  DLDS.Compression.Ancestry.AncestrySchedule.trace_frame (execute_phases k).1 (DLDS.Compression.Ancestry.AncestrySchedule.trace_frame (DLDS.Compression.Ancestry.AncestrySchedule.mue_output k).1 (DLDS.Compression.Ancestry.AncestrySchedule.initial_frame k))

theorem export_identity {k s} (frame : DLDS.Compression.Ancestry.AncestrySchedule.Frame k s) : _root_.DLDS.Compression.Output.exportState s=s := by
  have productionList : _root_.DLDS.Flow.ProductionRows.authorizedEntries s.graph s.productionList=s.productionList := by
    apply List.filter_eq_self.mpr
    intro e he
    exact (DLDS.Compression.SharingFamily.Preservation.and_true.mp (List.all_eq_true.mp frame.incidence.authorized e he)).2
  cases s
  simp only [_root_.DLDS.Compression.Output.exportState,productionList]

def packageOf (s : State) : DLDS.Package := ⟨s.graph,s.productionList,certificate s⟩
def package (k : Nat) := packageOf (_root_.DLDS.Compression.Output.exportState (execute k).state)


theorem package_identity (k : Nat) : package k=packageOf (execute k).state := by
  rw [package,export_identity (execute_frame k)]

theorem original_goal (k : Nat) :
    DLDS.hasGoal (DLDS.Size.SharingFamily.tree k).conclusion (execute k).state.graph=true := by
  have frame := execute_frame k
  apply (DLDS.Flow.Goal.hasRoot_iff _ _).mpr
  exact ⟨originalRoot k,frame.root.1,by rw [frame.root.2]; rfl,root_formula k⟩

theorem package_checked (k : Nat) :
    check (package k).productionList (package k).graph (package k).certificate=true := by
  have pass := (execute_phases k).2.2
  simp only [gate,Bool.and_eq_true] at pass
  simpa only [package_identity,packageOf] using pass.2

theorem roots (k : Nat) :
    evaluate (execute k).state.productionList (execute k).state.graph (stdFuel (execute k).state.graph)
      (originalRoot k)≠[] ∧
    ∀ n r,r∈evaluate (execute k).state.productionList (execute k).state.graph n (originalRoot k) →
      r.1=[] ∧ r.2=[] :=
  ⟨(gate_iff_live (execute_frame k)).mp (execute_phases k).2.2,
    fun n r hr=>zero_closed (execute_frame k) n _ (root_level k) r hr⟩


end DLDS.Compression.Output
