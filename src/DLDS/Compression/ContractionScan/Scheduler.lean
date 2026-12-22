import DLDS.Compression.Adoption

 

namespace DLDS.Compression.ContractionScan
open Fusion SharingFamily

/-- A pair of schedulers with matching optional next graphs can carry different tables and record different rejection messages. -/
theorem scan_graph_simulation (phase : Phase)
    (left right : (s : State) → Vertex → Vertex → Except (Reason × String) (Adaptive.Action s))
    (P : State → Prop) (permitted : State → Vertex × Vertex → Prop)
    (restart : ∀ s, ∀ p∈pending phase s.graph, permitted s p)
    (keep : ∀ s u v a, P s → permitted s (u,v) → left s u v=.ok a → P a.next)
    (matchStep : ∀ s, P s → ∀ b u v, permitted s (u,v) →
      ((left s u v).toOption.map (·.next.graph)) =
        ((right ⟨s.graph,b⟩ u v).toOption.map (·.next.graph)))
    (s : State) (sk : List Skip) (todo : List (Vertex × Vertex)) (hP : P s)
    (allowed : ∀ x∈todo, permitted s x) :
    ∀ (b : _root_.DLDS.Flow.ProductionList) (other : List Skip),
      (sk.map fun x => (x.left,x.right)) = (other.map fun x => (x.left,x.right)) →
      (DistinctUses.scanWith phase left s sk todo).state.graph =
        (DistinctUses.scanWith phase right ⟨s.graph,b⟩ other todo).state.graph := by
  fun_induction DistinctUses.scanWith phase left s sk todo with
  | case1 => intro b other _; rw [DistinctUses.scanWith]
  | case2 s sk u v rest seen ih =>
    intro b other keys
    have skip : skippedB other (key (u,v))=true := by simpa only [skippedB,←keys] using seen
    rw [DistinctUses.scanWith,if_pos skip]
    exact ih hP (fun x h => allowed x (List.mem_cons_of_mem _ h)) b other keys
  | case3 s sk u v rest unseen why msg chosen ih =>
    intro b other keys
    have skip : ¬skippedB other (key (u,v))=true := by simpa only [skippedB,←keys] using unseen
    have eq := matchStep s hP b u v (allowed _ List.mem_cons_self)
    rw [chosen] at eq
    cases res : right ⟨s.graph,b⟩ u v with
    | ok a => simp [res,Except.toOption] at eq
    | error e =>
      obtain ⟨tag,note⟩ := e
      rw [DistinctUses.scanWith,if_neg skip,res]
      exact ih hP (fun x h => allowed x (List.mem_cons_of_mem _ h)) b _ (by simp only [List.map_cons,keys])
  | case4 s sk u v rest unseen a chosen r ih =>
    intro b other keys
    have skip : ¬skippedB other (key (u,v))=true := by simpa only [skippedB,←keys] using unseen
    have eq := matchStep s hP b u v (allowed _ List.mem_cons_self)
    rw [chosen] at eq
    cases res : right ⟨s.graph,b⟩ u v with
    | error e => simp [res,Except.toOption] at eq
    | ok z =>
      have graph : a.next.graph=z.next.graph := by simpa only [res,Except.toOption,Option.map_some,Option.some.injEq] using eq
      rw [DistinctUses.scanWith,if_neg skip,res]
      have same := ih (keep _ _ _ _ hP (allowed _ List.mem_cons_self) chosen) (restart _) z.next.productionList other keys
      change (DistinctUses.scanWith phase left a.next sk (pending phase a.next.graph)).state.graph=_
      convert same using 1; simp [graph]

/-- A trial whose error or successful graph and name depend only on the graph gives the same final graph for any incoming table. -/
theorem scan_independent (phase : Phase)
    (step : (s : State) → Vertex → Vertex → Except (Reason × String) (Adaptive.Action s))
    (independent : ∀ (g : Graph) (a b : _root_.DLDS.Flow.ProductionList) (u v : Vertex),
      (step ⟨g,a⟩ u v).map (fun x => (x.name,x.next.graph)) =
      (step ⟨g,b⟩ u v).map (fun x => (x.name,x.next.graph)))
    (s : State) (sk : List Skip) (todo : List (Vertex × Vertex)) :
    ∀ b : _root_.DLDS.Flow.ProductionList, (DistinctUses.scanWith phase step s sk todo).state.graph =
      (DistinctUses.scanWith phase step ⟨s.graph,b⟩ sk todo).state.graph := by
  intro b
  apply scan_graph_simulation phase step step (fun _ => True) (fun _ _ => True)
    (by simp) (by simp) _ s sk todo trivial (by simp) b sk rfl
  intro x _ productionList u v _
  have eq := independent x.graph x.productionList productionList u v
  have proj := congrArg (fun z : Except (Reason × String) (String × Graph) => z.toOption.map Prod.snd) eq
  cases x with | mk g a =>
    cases h : step ⟨g,a⟩ u v <;> cases h' : step ⟨g,productionList⟩ u v <;> simpa [h,h',Except.map,Except.toOption] using proj

end DLDS.Compression.ContractionScan
