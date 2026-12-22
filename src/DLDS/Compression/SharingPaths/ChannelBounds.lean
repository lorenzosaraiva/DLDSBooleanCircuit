import DLDS.Compression.SharingFamily.Uniform.UniformRoutes.SingletonTrace
import DLDS.Compression.SharingPaths.ConsumerGeometry

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.Ancestry DLDS.Compression.Ancestry.Uniform
namespace DLDS.Size.SharingPaths

theorem separate_left_singleton {k s u v rest}
    (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (separate : p.edgeCase=false) :
    ∃ e, p.leftOutgoing=[e] := by
  have frame := DLDS.Compression.Ancestry.AncestrySchedule.trace_frame trace (DLDS.Compression.Ancestry.AncestrySchedule.initial_frame k)
  have pair := pending_pair .mue s.graph u v (by rw [head]; simp)
  have boundary := DLDS.Flow.Fusion.matched_boundary s.graph u v p matched
  have sep : p.leftOutgoing.all (fun e=>e.END != p.rightOutgoing.END)=true := by
    rcases deduction_separation s.graph u v p matched with common | different
    · simp_all
    · exact different
  have left : ∀ e∈p.leftOutgoing, e∈s.graph.EDGES ∧ e.START=u := by
    intro e he
    rw [boundary.outgoingLeft] at he
    exact List.mem_filter.mp he |>.imp_right (fun h => by simpa using h)
  have right : p.rightOutgoing∈s.graph.EDGES ∧ p.rightOutgoing.START=v := by
    have hm : p.rightOutgoing∈_root_.DLDS.Compression.MixedEliminationContraction.outgoing s.graph v := by rw [boundary.outgoingRight]; simp
    exact List.mem_filter.mp hm |>.imp_right (fun h => by simpa using h)
  have one : ∀ e∈p.leftOutgoing, ∀ f∈p.leftOutgoing, e=f := by
    intro e he f hf
    have ee := left e he
    have ff := left f hf
    have neqE : e.END≠p.rightOutgoing.END := by simpa using List.all_eq_true.mp sep e he
    have neqF : f.END≠p.rightOutgoing.END := by simpa using List.all_eq_true.mp sep f hf
    have choices := three_consumers_collide trace head e f p.rightOutgoing ee.1 ff.1 right.1
      (by rw [ee.2]) (by rw [ff.2]) (by rw [right.2,pair.2.2.2.1])
      (by rw [ee.2,ff.2]) (by rw [ee.2,right.2,pair.2.2.2.2])
    have ends : e.END=f.END := by tauto
    exact DLDS.Compression.Ancestry.AncestrySchedule.mue_simple trace e ee.1 f ff.1 (ee.2.trans ff.2.symm) ends
  have nonempty : p.leftOutgoing≠[] := by
    rw [boundary.outgoingLeft]
    exact outgoing_exists frame u pair.1 (DLDS.Flow.Fusion.matched_pair _ _ _ _ matched).2.2.1
  have nodup : p.leftOutgoing.Nodup := by
    rw [boundary.outgoingLeft]
    exact (DLDS.Compression.Ancestry.AncestrySchedule.trace_selection trace (DLDS.Compression.Ancestry.AncestrySchedule.initial_frame k) (DLDS.Compression.Ancestry.AncestrySchedule.initial_selection k).1
      (DLDS.Compression.Ancestry.AncestrySchedule.initial_selection k).2).2.filter _
  obtain ⟨e,he⟩ := List.exists_mem_of_ne_nil p.leftOutgoing nonempty
  refine ⟨e,List.perm_singleton.mp ?_⟩
  apply (List.perm_ext_iff_of_nodup nodup (by simp)).mpr
  intro f
  simp only [List.mem_singleton]
  exact ⟨fun hf => one f hf e he,fun eq => eq ▸ he⟩


theorem deduction_channels_le_two {k s u v rest}
    (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace .mue (initial k) s)
    (head : pending .mue s.graph=(u,v)::rest) (p : DLDS.Compression.Contraction.Plan)
    (matched : DLDS.Compression.Contraction.plan s.graph u v=.ok p) (separate : p.edgeCase=false) :
    p.leftColour≤2 ∧ p.rightColour≤2 := by
  have fields := _root_.DLDS.Flow.First.matched_channels s.graph u v p matched
  have left : p.leftColour≤1 := by rw [fields.1]; split <;> omega
  refine ⟨by omega,?_⟩
  rw [fields.2]
  split
  · omega
  · split
    · rename_i collapsed
      have flag : u.COLLAPSED=true := by simpa using collapsed
      obtain ⟨e,single⟩ := separate_left_singleton trace head p matched separate
      have boundary := DLDS.Flow.Fusion.matched_boundary s.graph u v p matched
      have pair := pending_pair .mue s.graph u v (by rw [head]; simp)
      have zero := (DLDS.Compression.Ancestry.AncestrySchedule.mue_singleton_lambda trace u pair.1 flag e
        (by simpa only [boundary.outgoingLeft] using single)).1
      simp [single,DLDS.Compression.Contraction.nextColour,zero]
    · split <;> omega

end DLDS.Size.SharingPaths
