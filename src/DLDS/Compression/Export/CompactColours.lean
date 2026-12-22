import DLDS.Compression.Driver.CombinedRoutesScan

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Flow.Compact
open DLDS.Compression.Ancestry.Uniform

def Colours (d : Graph) (B : Nat) : Prop := ∀ e ∈ d.EDGES, e.COLOUR ≤ B

theorem next_colour_bound (xs : List Deduction) (B : Nat) (h : ∀ e ∈ xs, e.COLOUR ≤ B) :
    DLDS.Compression.Contraction.nextColour xs ≤ B+1 := by
  have fold : ∀ n, n ≤ B → xs.foldl (fun n e => max n e.COLOUR) n ≤ B := by
    induction xs with
    | nil => intro n hn; exact hn
    | cons e xs ih =>
      intro n hn
      exact ih (fun x hx => h x (List.mem_cons_of_mem _ hx)) _ (max_le hn (h e (by simp)))
  exact Nat.add_le_add_right (fold 0 (Nat.zero_le _)) 1

theorem deduction_channels (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) (B : Nat)
    (before : Colours s.graph B) (matched : DLDS.Compression.Contraction.plan s.graph u v = .ok p) :
    p.leftColour ≤ B+2 ∧ p.rightColour ≤ B+2 := by
  have channels := DLDS.Flow.First.matched_channels s.graph u v p matched
  have left : p.leftColour ≤ 1 := by rw [channels.1]; split <;> omega
  have boundary := DLDS.Flow.Fusion.matched_boundary s.graph u v p matched
  have next : DLDS.Compression.Contraction.nextColour p.leftOutgoing ≤ B+1 := by
    apply next_colour_bound
    intro e he
    rw [boundary.outgoingLeft] at he
    exact before e (List.mem_filter.mp he).1
  refine ⟨by omega,?_⟩
  rw [channels.2]
  split <;> try omega
  split <;> try omega
  split <;> omega

theorem deduction_colours (s : State) (u v : Vertex) (p : DLDS.Compression.Contraction.Plan) (B : Nat)
    (before : Colours s.graph B) (matched : DLDS.Compression.Contraction.plan s.graph u v = .ok p) :
    Colours (DLDS.Compression.Ancestry.deduction s u v p).graph (B+2) := by
  have channels := deduction_channels s u v p B before matched
  intro e he
  obtain ⟨prior,ho,rfl⟩ := (deduction_collapse s u v p matched).edges e he
  have bound := before prior ho
  dsimp [transportDeduction,transportUse]
  split <;> split <;> try omega
  all_goals repeat' first | omega | split

theorem fan_colours (s : State) (u v : Vertex) (p : DLDS.Compression.Fan.Plan) (B : Nat)
    (different : u ≠ v) (same : u.FORMULA = v.FORMULA)
    (before : Colours s.graph B) (matched : DLDS.Compression.Fan.plan s u v = .ok p) :
    Colours (DLDS.Compression.Fan.applyPlan s u v p).graph (B+2) := by
  have frame := DLDS.Compression.Fan.plan_presentation s u v p matched
  have priorBound : ∀ e ∈ p.priorUses, e.COLOUR ≤ B := by
    intro e he
    rw [frame.prior] at he
    exact before e ((DLDS.Compression.Fan.outgoing_member _ _ _).mp he).1
  have channel : p.channel ≤ B+1 := by
    rw [frame.channel]
    cases h : p.common with
    | nil => exact next_colour_bound _ _ priorBound
    | cons e rest =>
      have found := (List.mem_filter.mp (frame.groups ▸ (show e ∈ p.common by rw [h]; simp))).1
      exact (priorBound e found).trans (by omega)
  intro e he
  obtain ⟨prior,ho,rfl⟩ := (fan_collapse s u v p different same matched).edges e he
  have bound := before prior ho
  unfold DLDS.Compression.SharingFamily.Preservation.fanEdge
  split <;> dsimp [_root_.DLDS.Compression.MixedEliminationContraction.rewriteDeduction] <;> omega

theorem recolour_colours (s : State) (selected : Deduction) (B : Nat) (before : Colours s.graph B) :
    Colours (DLDS.Compression.JointRecolour.apply s selected).graph B := by
  intro e he
  obtain ⟨prior,ho,rfl⟩ := List.mem_map.mp (List.mem_eraseDups.mp he)
  have h := before prior ho
  unfold DLDS.Compression.JointRecolour.edgeMap
  split
  · change 0 ≤ B
    omega
  · exact h

theorem joint_colours (s : State) (u v : Vertex) (z : State) (B : Nat)
    (different : u ≠ v) (same : u.FORMULA = v.FORMULA) (before : Colours s.graph B)
    (chosen : joint s u v = some z) : Colours z.graph (B+2) := by
  simp only [joint,Bind.bind,Option.bind] at chosen
  cases hp : DLDS.Compression.Fan.plan s u v with
  | error msg => simp [hp,Except.toOption] at chosen
  | ok p =>
    simp only [hp,Except.toOption] at chosen
    repeat' first | contradiction | split at chosen | dsimp at chosen
    all_goals cases chosen; exact recolour_colours _ _ _ (fan_colours s u v p B different same before hp)

theorem next_colours (phase : Phase) (s : State) (u v : Vertex) (name : String) (z : State) (B : Nat)
    (different : u ≠ v) (same : u.FORMULA = v.FORMULA) (before : Colours s.graph B)
    (chosen : DLDS.Compression.Ancestry.AncestrySchedule.next phase s u v = some (name,z)) : Colours z.graph (B+2) := by
  cases phase with
  | mue =>
    simp only [DLDS.Compression.Ancestry.AncestrySchedule.next] at chosen
    split at chosen
    · rename_i p hp
      split at chosen
      · cases chosen; exact deduction_colours s u v p B before hp
      · contradiction
    · cases h : joint s u v with
      | none => simp [h] at chosen
      | some out =>
        simp only [h,Option.map_some,Option.some.injEq,Prod.mk.injEq] at chosen
        rcases chosen with ⟨rfl,rfl⟩
        exact joint_colours s u v out B different same before h
  | mde =>
    obtain ⟨l,r,model⟩ := DLDS.Compression.Ancestry.Existence.next_model s u v name z chosen
    rw [model.1]
    intro e he
    obtain ⟨prior,ho,rfl⟩ := (mde_collapse s u v l r same).edges e he
    exact (before prior ho).trans (by omega)

theorem action_colours (phase : Phase) (s : State) (u v : Vertex) (a : DLDS.Compression.Adaptive.Action s) (B : Nat)
    (different : u ≠ v) (same : u.FORMULA = v.FORMULA) (before : Colours s.graph B)
    (chosen : DLDS.Compression.Ancestry.AncestrySchedule.action phase s u v = some a) : Colours a.next.graph (B+2) := by
  unfold DLDS.Compression.Ancestry.AncestrySchedule.action at chosen
  cases h : DLDS.Compression.Ancestry.AncestrySchedule.next phase s u v with
  | none => simp [h] at chosen
  | some out =>
    rcases out with ⟨name,z⟩
    simp only [h,Bind.bind,Option.bind] at chosen
    split at chosen
    · cases chosen; exact next_colours phase s u v name z B different same before h
    · contradiction

theorem trace_colours {phase s z} (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace phase s z) (B : Nat)
    (before : Colours s.graph B) :
    ∀ e ∈ z.graph.EDGES, e.COLOUR+2*z.graph.NODES.length ≤ B+2*s.graph.NODES.length := by
  induction trace generalizing B with
  | refl => intro e he; have := before e he; omega
  | @step s z u v rest a head chosen tail ih =>
    have pair := pending_pair phase s.graph u v (by rw [head]; simp)
    have child := action_colours phase s u v a B pair.2.2.1 pair.2.2.2.2 before chosen
    intro e he
    have bound := ih (B+2) child e he
    have decrease := a.decreases
    omega

theorem trace_nodes_le {phase s z} (trace : DLDS.Compression.Ancestry.AncestrySchedule.Trace phase s z) :
    z.graph.NODES.length ≤ s.graph.NODES.length := by
  induction trace with
  | refl => exact Nat.le_refl _
  | @step s z u v rest a head chosen tail ih => exact ih.trans (Nat.le_of_lt a.decreases)

theorem hc_colour_bound (k : Nat) : Colours (DLDS.Compression.Output.execute k).state.graph
    (2*(DLDS.Size.SharingFamily.tree k).nodeCount) := by
  have startColours : Colours (initial k).graph 0 := by
    intro e he
    have zero := DLDS.Compression.HorizontalCompressionInput.ndTreeToGraph_edges_colour_zero (DLDS.Size.SharingFamily.tree k) e he
    omega
  have first := trace_colours (DLDS.Compression.Ancestry.AncestrySchedule.mue_output k).1 0 startColours
  have startCount : (initial k).graph.NODES.length = (DLDS.Size.SharingFamily.tree k).nodeCount :=
    encodeNDTreeAt_nodes_length _ _ _
  let B := 2*(DLDS.Size.SharingFamily.tree k).nodeCount-2*(DLDS.Compression.Ancestry.AncestrySchedule.runPhase .mue (initial k)).state.graph.NODES.length
  have middle : Colours (DLDS.Compression.Ancestry.AncestrySchedule.runPhase .mue (initial k)).state.graph B := by
    intro e he; have h := first e he; dsimp [B]; omega
  have second := trace_colours (DLDS.Compression.Output.execute_phases k).1 B middle
  intro e he
  have h := second e he
  have decreasing := trace_nodes_le (DLDS.Compression.Ancestry.AncestrySchedule.mue_output k).1
  dsimp [B] at h
  omega

end DLDS.Flow.Compact
