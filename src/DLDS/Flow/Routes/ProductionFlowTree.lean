import DLDS.Compression.Input.TreeEncodingInvariants
import DLDS.Flow.Routes.ProductionFlow

 

open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.GridCertificateSoundness DLDS.Flow.FlowBranchingGridBridge
open DLDS.Compression.HorizontalCompressionInput

namespace DLDS.Flow.ProductionFlow

@[reducible] def Ports : DLDS.NaturalDeduction.Tree → Type
  | .hyp _ => Unit
  | .intro _ _ t => Option (Ports t)
  | .elim _ _ t u => Option (Sum (Ports t) (Ports u))

def rootPort : (t : DLDS.NaturalDeduction.Tree) → Ports t
  | .hyp _ => ()
  | .intro .. => none
  | .elim .. => none

def treeSpec : (t : DLDS.NaturalDeduction.Tree) → Spec (Ports t)
  | .hyp a => ⟨fun _ => a, fun _ => .hyp [.plain]⟩
  | .intro a b t =>
      ⟨fun p => match p with | none => a >> b | some p => (treeSpec t).formula p,
       fun p => match p with
         | none => .intro a ⟨some (rootPort t), 0, _root_.DLDS.Flow.normalizeDep t.dependencies⟩ []
         | some p => ((treeSpec t).rule p).map some⟩
  | .elim a b t u =>
      ⟨fun p => match p with
         | none => b
         | some (.inl p) => (treeSpec t).formula p
         | some (.inr p) => (treeSpec u).formula p,
       fun p => match p with
         | none => .elim ⟨some (.inl (rootPort t)), 0, _root_.DLDS.Flow.normalizeDep t.dependencies⟩
             ⟨some (.inr (rootPort u)), 0, _root_.DLDS.Flow.normalizeDep u.dependencies⟩ []
         | some (.inl p) => ((treeSpec t).rule p).map (some ∘ Sum.inl)
         | some (.inr p) => ((treeSpec u).rule p).map (some ∘ Sum.inr)⟩

@[simp] theorem tree_root_formula (t : DLDS.NaturalDeduction.Tree) :
    (treeSpec t).formula (rootPort t) = t.conclusion := by cases t <;> rfl

theorem typed_at_map (s : Spec ι) (t : Spec κ) (f : ι → κ) (p : ι)
    (forms : ∀ q, t.formula (f q) = s.formula q)
    (rule : t.rule (f p) = (s.rule p).map f) (typed : WellTyped s) :
    match t.rule (f p) with
    | .hyp _ => True
    | .intro a u _ => t.formula (f p) = a >> t.formula u.port
    | .elim major minor _ => t.formula major.port = t.formula minor.port >> t.formula (f p) := by
  have h := typed p
  rw [rule]
  cases hr : s.rule p <;> simpa [Rule.map, Use.map, forms, hr] using h

theorem tree_typed (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB = true) : WellTyped (treeSpec t) := by
  induction t with
  | hyp a => intro p; trivial
  | intro a b t ih =>
      simp only [DLDS.NaturalDeduction.Tree.wellFormedB, Bool.and_eq_true, beq_iff_eq] at wf
      intro p
      cases p with
      | none => simpa [treeSpec, tree_root_formula] using congrArg (Formula.implication a) wf.2.symm
      | some p => exact typed_at_map (treeSpec t) _ some p (fun _ => rfl) rfl (ih wf.1)
  | elim a b t u iht ihu =>
      simp only [DLDS.NaturalDeduction.Tree.wellFormedB, Bool.and_eq_true, beq_iff_eq] at wf
      intro p
      cases p with
      | none => simp [treeSpec, tree_root_formula, wf.2, wf.1.2]
      | some p =>
          cases p with
          | inl p =>
              exact typed_at_map (treeSpec t) _ (some ∘ Sum.inl) p
                (fun _ => rfl) rfl (iht wf.1.1.1)
          | inr p =>
              exact typed_at_map (treeSpec u) _ (some ∘ Sum.inr) p
                (fun _ => rfl) rfl (ihu wf.1.1.2)

@[simp] theorem cross_zero_self (p : ι) (dep : Dep) :
    cross (Use.mk p 0 dep) (dep, []) = some [] := by
  simp [cross, depSetEq_self, consume]

theorem tree_root_routes (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB = true)
    (fuel : Nat) (enough : t.height < fuel) :
    evaluate (treeSpec t) fuel (rootPort t) = [(_root_.DLDS.Flow.normalizeDep t.dependencies, [])] := by
  induction t generalizing fuel with
  | hyp a =>
      cases fuel with
      | zero => simp at enough
      | succ n => rfl
  | intro a b t ih =>
      simp only [DLDS.NaturalDeduction.Tree.wellFormedB, Bool.and_eq_true, beq_iff_eq] at wf
      cases fuel with
      | zero => omega
      | succ n =>
          have enough' : t.height < n := by simp only [DLDS.NaturalDeduction.Tree.height] at enough; omega
          have emb := evaluate_embedding (treeSpec t) (treeSpec (.intro a b t)) some
            (fun _ => rfl) (fun _ => rfl) n (rootPort t)
          change (evaluate (treeSpec (.intro a b t)) n (some (rootPort t))).flatMap
            (fun r => match cross (Use.mk (some (rootPort t)) 0 (_root_.DLDS.Flow.normalizeDep t.dependencies)) r with
              | none => []
              | some tail => (continuations true tail ([] : List (Seed (Ports (.intro a b t))))).map
                  (fun word => (depRemove r.1 a, word))) = _
          rw [emb, ih wf.1 n enough']
          simp [cross_zero_self, continuations, normalize_dependencies_intro]
  | elim a b t u iht ihu =>
      simp only [DLDS.NaturalDeduction.Tree.wellFormedB, Bool.and_eq_true, beq_iff_eq] at wf
      cases fuel with
      | zero => omega
      | succ n =>
          have ht : t.height < n := by simp only [DLDS.NaturalDeduction.Tree.height] at enough; omega
          have hu : u.height < n := by simp only [DLDS.NaturalDeduction.Tree.height] at enough; omega
          have em := evaluate_embedding (treeSpec t) (treeSpec (.elim a b t u))
            (some ∘ Sum.inl) (fun _ => rfl) (fun _ => rfl) n (rootPort t)
          have en := evaluate_embedding (treeSpec u) (treeSpec (.elim a b t u))
            (some ∘ Sum.inr) (fun _ => rfl) (fun _ => rfl) n (rootPort u)
          dsimp only [Function.comp_apply] at em en
          change (evaluate (treeSpec (.elim a b t u)) n (some (.inl (rootPort t)))).flatMap
            (fun rm => (evaluate (treeSpec (.elim a b t u)) n (some (.inr (rootPort u)))).flatMap
              (fun rn => match cross (Use.mk (ι := Ports (.elim a b t u))
                  (some (Sum.inl (rootPort t))) 0 (_root_.DLDS.Flow.normalizeDep t.dependencies)) rm,
                  cross (Use.mk (ι := Ports (.elim a b t u))
                    (some (Sum.inr (rootPort u))) 0 (_root_.DLDS.Flow.normalizeDep u.dependencies)) rn with
                | some left, some right => if left == right then
                    (continuations true left ([] : List (Seed (Ports (.elim a b t u))))).map
                      (fun word => (mergeDependencies rn.1 rm.1, word)) else []
                | _, _ => [])) = _
          rw [em, en, iht wf.1.1.1 n ht, ihu wf.1.1.2 n hu]
          simp [cross_zero_self, continuations, normalize_dependencies_elim]


def placement : (t : DLDS.NaturalDeduction.Tree) → Nat → Nat → Ports t → Vertex
  | .hyp a, level, next, _ => (encodeNDTreeAt (.hyp a) level next).root
  | .intro a b t, level, next, none => (encodeNDTreeAt (.intro a b t) level next).root
  | .intro _ _ t, level, next, some p => placement t (level+1) (next+1) p
  | .elim a b t u, level, next, none => (encodeNDTreeAt (.elim a b t u) level next).root
  | .elim _ _ t _, level, next, some (.inl p) => placement t (level+1) (next+1) p
  | .elim _ _ t u, level, next, some (.inr p) =>
      placement u (level+1) (encodeNDTreeAt t (level+1) (next+1)).next p

theorem placement_formula (t : DLDS.NaturalDeduction.Tree) (level next : Nat) (p : Ports t) :
    (placement t level next p).FORMULA = (treeSpec t).formula p := by
  induction t generalizing level next with
  | hyp a => rfl
  | intro a b t ih => cases p with
      | none => rfl
      | some p => exact ih _ _ p
  | elim a b t u iht ihu => cases p with
      | none => rfl
      | some p => cases p with
          | inl p => exact iht _ _ p
          | inr p => exact ihu _ _ p

def ports : (t : DLDS.NaturalDeduction.Tree) → List (Ports t)
  | .hyp _ => [()]
  | .intro _ _ t => none :: (ports t).map some
  | .elim _ _ t u => none :: ((ports t).map (some ∘ Sum.inl) ++
      (ports u).map (some ∘ Sum.inr))

theorem placement_nodes (t : DLDS.NaturalDeduction.Tree) (level next : Nat) :
    (ports t).map (placement t level next) = (encodeNDTreeAt t level next).nodes := by
  induction t generalizing level next with
  | hyp a => rfl
  | intro a b t ih =>
      simp only [ports, List.map_cons, List.map_map]
      change (encodeNDTreeAt (.intro a b t) level next).root ::
        (ports t).map (placement t (level+1) (next+1)) = _
      rw [ih]
      rfl
  | elim a b t u iht ihu =>
      simp only [ports, List.map_cons, List.map_append, List.map_map]
      change (encodeNDTreeAt (.elim a b t u) level next).root ::
        ((ports t).map (placement t (level+1) (next+1)) ++
          (ports u).map (placement u (level+1) (encodeNDTreeAt t (level+1) (next+1)).next)) = _
      rw [iht, ihu]
      rfl

@[simp] theorem placement_root (t : DLDS.NaturalDeduction.Tree) (level next : Nat) :
    placement t level next (rootPort t) = (encodeNDTreeAt t level next).root := by
  cases t <;> rfl

theorem ports_complete (t : DLDS.NaturalDeduction.Tree) (p : Ports t) : p ∈ ports t := by
  induction t with
  | hyp a => cases p; simp [ports]
  | intro a b t ih => cases p <;> simp [ports, ih]
  | elim a b t u iht ihu =>
      cases p with
      | none => simp [ports]
      | some p => cases p <;> simp [ports, iht, ihu, Function.comp_def]

def incidence (s : Spec ι) (loc : ι → Vertex) (p : ι) : List Deduction :=
  (s.rule p).inputs.map fun use => use.edge loc p

theorem incidence_embedding (s : Spec ι) (t : Spec κ) (f : ι → κ)
    (loc : ι → Vertex) (loc' : κ → Vertex) (p : ι)
    (locations : ∀ q, loc' (f q) = loc q)
    (rule : t.rule (f p) = (s.rule p).map f) :
    incidence t loc' (f p) = incidence s loc p := by
  simp [incidence, rule, inputs_map, List.map_map, Function.comp_def, edge_map f loc loc' locations]

theorem placement_edges (t : DLDS.NaturalDeduction.Tree) (level next : Nat) :
    (ports t).flatMap (incidence (treeSpec t) (placement t level next)) =
      (encodeNDTreeAt t level next).edges := by
  induction t generalizing level next with
  | hyp a => rfl
  | intro a b t ih =>
      have sub : ∀ p, incidence (treeSpec (.intro a b t)) (placement (.intro a b t) level next)
          (some p) = incidence (treeSpec t) (placement t (level+1) (next+1)) p := by
        intro p
        exact incidence_embedding (treeSpec t) _ some _ _ p (fun _ => rfl) rfl
      simp only [ports, List.flatMap_cons, List.flatMap_map]
      simp only [Function.comp_def, sub]
      rw [ih]
      simp [incidence, treeSpec, Rule.inputs, Use.edge, placement, placement_root, encodeNDTreeAt]
  | elim a b t u iht ihu =>
      have sm : ∀ p, incidence (treeSpec (.elim a b t u)) (placement (.elim a b t u) level next)
          (some (.inl p)) = incidence (treeSpec t) (placement t (level+1) (next+1)) p := by
        intro p
        exact incidence_embedding (treeSpec t) _ (some ∘ Sum.inl) _ _ p (fun _ => rfl) rfl
      have sn : ∀ p, incidence (treeSpec (.elim a b t u)) (placement (.elim a b t u) level next)
          (some (.inr p)) = incidence (treeSpec u)
            (placement u (level+1) (encodeNDTreeAt t (level+1) (next+1)).next) p := by
        intro p
        exact incidence_embedding (treeSpec u) _ (some ∘ Sum.inr) _ _ p (fun _ => rfl) rfl
      simp only [ports, List.flatMap_cons, List.flatMap_append, List.flatMap_map, Function.comp_def, sm, sn]
      rw [iht, ihu]
      simp [incidence, treeSpec, Rule.inputs, Use.edge, placement, placement_root, encodeNDTreeAt]

theorem tree_realizes (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB = true) :
    Realizes (treeSpec t) (placement t 0 1) (ndTreeToGraph t) := by
  refine ⟨tree_typed t wf, placement_formula t 0 1, ?_, ?_⟩
  · intro p
    change placement t 0 1 p ∈ (encodeNDTreeAt t 0 1).nodes
    rw [← placement_nodes]
    exact List.mem_map.mpr ⟨p, ports_complete t p, rfl⟩
  · intro p u hu
    change u.edge (placement t 0 1) p ∈ (encodeNDTreeAt t 0 1).edges
    rw [← placement_edges]
    exact List.mem_flatMap.mpr ⟨p, ports_complete t p, List.mem_map.mpr ⟨u, hu, rfl⟩⟩

theorem placement_level_lower (t : DLDS.NaturalDeduction.Tree) (level next : Nat) (p : Ports t) :
    level ≤ (placement t level next p).LEVEL := by
  induction t generalizing level next with
  | hyp a => simp [placement]
  | intro a b t ih =>
      cases p with
      | none => simp [placement]
      | some p => exact Nat.le_trans (by omega) (ih (level+1) (next+1) p)
  | elim a b t u iht ihu =>
      cases p with
      | none => simp [placement]
      | some p => cases p with
          | inl p => exact Nat.le_trans (by omega) (iht (level+1) (next+1) p)
          | inr p => exact Nat.le_trans (by omega) (ihu (level+1) _ p)


theorem plain_seeds_map (f : ι → κ) (rule : Rule ι)
    (h : ∀ seed ∈ rule.seeds, seed = .plain) :
    ∀ seed ∈ (rule.map f).seeds, seed = .plain := by
  intro seed member
  rw [seeds_map] at member
  obtain ⟨prior, hm, rfl⟩ := List.mem_map.mp member
  rw [h prior hm]
  rfl

theorem tree_seeds_plain (t : DLDS.NaturalDeduction.Tree) (p : Ports t) :
    ∀ seed ∈ ((treeSpec t).rule p).seeds, seed = .plain := by
  induction t with
  | hyp a => simp [treeSpec, Rule.seeds]
  | intro a b t ih =>
      cases p with
      | none => simp [treeSpec, Rule.seeds]
      | some p => exact plain_seeds_map some _ (ih p)
  | elim a b t u iht ihu =>
      cases p with
      | none => simp [treeSpec, Rule.seeds]
      | some p => cases p with
          | inl p => exact plain_seeds_map (some ∘ Sum.inl) _ (iht p)
          | inr p => exact plain_seeds_map (some ∘ Sum.inr) _ (ihu p)


end DLDS.Flow.ProductionFlow
