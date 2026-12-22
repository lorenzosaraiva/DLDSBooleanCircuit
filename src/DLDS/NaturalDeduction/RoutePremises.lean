import DLDS.Flow.Routes.RouteFlow.Model
import DLDS.Graph.DLDS

 

set_option linter.unusedSimpArgs false


open DLDS.Flow.Semantic

namespace DLDS.Flow.Routes


lemma incoming_loop_eq_filter (v : Vertex) :
    ∀ edges : List Deduction,
      Graph.neighborhood.incoming.loop v edges = edges.filter (fun e => decide (e.END = v))
  | [] => by rw [Graph.neighborhood.incoming.loop.eq_1]; rfl
  | e :: es => by
      rw [Graph.neighborhood.incoming.loop.eq_2]
      by_cases h : e.END = v
      · simp [h, incoming_loop_eq_filter v es]
      · simp [h, incoming_loop_eq_filter v es]

lemma incoming_eq_filter (v : Vertex) (d : Graph) :
    Graph.neighborhood.incoming v d = d.EDGES.filter (fun e => decide (e.END = v)) := by
  rw [Graph.neighborhood.incoming.eq_1]
  exact incoming_loop_eq_filter v d.EDGES

lemma outgoing_loop_eq_filter (v : Vertex) :
    ∀ edges : List Deduction,
      Graph.neighborhood.outgoing.loop v edges = edges.filter (fun e => decide (e.START = v))
  | [] => by rw [Graph.neighborhood.outgoing.loop.eq_1]; rfl
  | e :: es => by
      rw [Graph.neighborhood.outgoing.loop.eq_2]
      by_cases h : e.START = v
      · simp [h, outgoing_loop_eq_filter v es]
      · simp [h, outgoing_loop_eq_filter v es]

lemma outgoing_eq_filter (v : Vertex) (d : Graph) :
    Graph.neighborhood.outgoing v d = d.EDGES.filter (fun e => decide (e.START = v)) := by
  rw [Graph.neighborhood.outgoing.eq_1]
  exact outgoing_loop_eq_filter v d.EDGES

/--  `predsOf` through `Graph.neighborhood.incoming`.  -/
lemma predsOf_eq (d : Graph) (v : Vertex) :
    predsOf d v = ((Graph.neighborhood.incoming v d).map (·.START)).eraseDups := by
  unfold predsOf
  rw [incoming_eq_filter]


lemma formula_ne_implication_self (α β : Formula) :
    ¬ (α = Formula.implication α β) := by
  intro h
  have hs : sizeOf α = sizeOf (Formula.implication α β) := congrArg sizeOf h
  simp at hs
  omega

/--  Two formulas cannot each be an implication with the other as antecedent.  -/
lemma not_mutual_implication {a b c : Formula}
    (h1 : a = Formula.implication b c) :
    ¬ (b = Formula.implication a c) := by
  intro h2
  have s1 : sizeOf a = 1 + sizeOf b + sizeOf c := by rw [h1]; simp
  have s2 : sizeOf b = 1 + sizeOf a + sizeOf c := by rw [h2]; simp
  omega


lemma eraseDups_pair {a b : Vertex} (h : a ≠ b) :
    [a, b].eraseDups = [a, b] := by
  have hbeq : (b == a) = false := by
    rw [beq_eq_false_iff_ne]
    exact fun hh => h hh.symm
  simp [List.eraseDups, List.eraseDupsBy, List.eraseDupsBy.loop, hbeq]

lemma depSetEq_self (l : Dep) : depSetEq l l = true := by
  unfold depSetEq
  rw [Bool.and_eq_true]
  constructor <;>
  · rw [List.all_eq_true]
    intro x hx
    rw [List.any_eq_true]
    exact ⟨x, hx, by simp⟩


lemma filter_length_lt_of_mem {α : Type _} {p q : α → Bool} :
    ∀ l : List α, (∀ x ∈ l, p x = true → q x = true) →
      ∀ a ∈ l, q a = true → p a = false →
      (l.filter p).length < (l.filter q).length := by
  intro l
  induction l with
  | nil => intro _ a ha; simp at ha
  | cons x xs ih =>
      intro hmono a ha hqa hpa
      have hmono' : ∀ y ∈ xs, p y = true → q y = true :=
        fun y hy => hmono y (List.mem_cons_of_mem x hy)
      have hle : ∀ (l' : List α), (∀ y ∈ l', p y = true → q y = true) →
          (l'.filter p).length ≤ (l'.filter q).length := by
        intro l'
        induction l' with
        | nil => intro _; simp
        | cons z zs ihz =>
            intro hm
            have hm' : ∀ y ∈ zs, p y = true → q y = true :=
              fun y hy => hm y (List.mem_cons_of_mem z hy)
            by_cases hpz : p z = true
            · have hqz := hm z (List.mem_cons_self ..) hpz
              simp [List.filter_cons, hpz, hqz]
              exact ihz hm'
            · have hpz' : p z = false := by
                cases h : p z with
                | true => exact absurd h hpz
                | false => rfl
              by_cases hqz : q z = true
              · simp [List.filter_cons, hpz', hqz]
                exact Nat.le_succ_of_le (ihz hm')
              · have hqz' : q z = false := by
                  cases h : q z with
                  | true => exact absurd h hqz
                  | false => rfl
                simp [List.filter_cons, hpz', hqz']
                exact ihz hm'
      by_cases hpx : p x = true
      · have hqx := hmono x (List.mem_cons_self ..) hpx
        have hax : a ∈ xs := by
          cases ha with
          | head => rw [hpx] at hpa; cases hpa
          | tail _ h => exact h
        have := ih hmono' a hax hqa hpa
        simp [List.filter_cons, hpx, hqx]
        omega
      · have hpx' : p x = false := by
          cases h : p x with
          | true => exact absurd h hpx
          | false => rfl
        by_cases hqx : q x = true
        · have := hle xs hmono'
          simp [List.filter_cons, hpx', hqx]
          omega
        · have hqx' : q x = false := by
            cases h : q x with
            | true => exact absurd h hqx
            | false => rfl
          have hax : a ∈ xs := by
            cases ha with
            | head => rw [hqx'] at hqa; cases hqa
            | tail _ h => exact h
          have := ih hmono' a hax hqa hpa
          simp [List.filter_cons, hpx', hqx']
          omega


def countAbove (d : Graph) (v : Vertex) : Nat :=
  (d.NODES.filter (fun u => decide (v.LEVEL < u.LEVEL))).length

lemma countAbove_le (d : Graph) (v : Vertex) :
    countAbove d v ≤ d.NODES.length :=
  List.length_filter_le _ _

lemma countAbove_lt_of_level_succ (d : Graph) {u v : Vertex}
    (hu : u ∈ d.NODES) (hlvl : u.LEVEL = v.LEVEL + 1) :
    countAbove d u < countAbove d v := by
  apply filter_length_lt_of_mem d.NODES ?_ u hu ?_ ?_
  · intro x _ hx
    have hx' : u.LEVEL < x.LEVEL := of_decide_eq_true hx
    exact decide_eq_true (by omega)
  · exact decide_eq_true (by omega)
  · simp


lemma classifyRule?_intro_inversion {d : Graph} {v : Vertex} {p : Deduction}
    (hclass : classifyRule? v d = some (DLDSRuleClass.intro p)) :
    v.HYPOTHESIS = false ∧ Graph.neighborhood.incoming v d = [p] ∧
      consequent? v.FORMULA = some p.START.FORMULA := by
  unfold classifyRule? at hclass
  by_cases hhyp : v.HYPOTHESIS = true
  · simp [hhyp] at hclass
  · have hhypf : v.HYPOTHESIS = false := by
      cases h : v.HYPOTHESIS with
      | true => exact absurd h hhyp
      | false => rfl
    simp [hhyp] at hclass
    cases hinc : Graph.neighborhood.incoming v d with
    | nil => simp [hinc] at hclass
    | cons e es =>
        cases es with
        | nil =>
            simp [hinc] at hclass
            obtain ⟨hcons, hp⟩ := hclass
            subst hp
            exact ⟨hhypf, rfl, hcons⟩
        | cons e2 es2 =>
            cases es2 with
            | nil =>
                simp [hinc] at hclass
                split at hclass <;> simp at hclass
            | cons e3 es3 => simp [hinc] at hclass

lemma classifyRule?_elim_inversion {d : Graph} {v : Vertex}
    {major minor : Deduction}
    (hclass : classifyRule? v d = some (DLDSRuleClass.elim major minor)) :
    v.HYPOTHESIS = false ∧
      (Graph.neighborhood.incoming v d = [major, minor] ∨
       Graph.neighborhood.incoming v d = [minor, major]) := by
  unfold classifyRule? at hclass
  by_cases hhyp : v.HYPOTHESIS = true
  · simp [hhyp] at hclass
  · have hhypf : v.HYPOTHESIS = false := by
      cases h : v.HYPOTHESIS with
      | true => exact absurd h hhyp
      | false => rfl
    simp [hhyp] at hclass
    cases hinc : Graph.neighborhood.incoming v d with
    | nil => simp [hinc] at hclass
    | cons e es =>
        cases es with
        | nil => simp [hinc] at hclass
        | cons e2 es2 =>
            cases es2 with
            | nil =>
                simp [hinc] at hclass
                by_cases h12 :
                    e.START.FORMULA = Formula.implication e2.START.FORMULA v.FORMULA
                · simp [h12] at hclass
                  obtain ⟨hmaj, hmin⟩ := hclass
                  subst hmaj; subst hmin
                  exact ⟨hhypf, Or.inl rfl⟩
                · simp [h12] at hclass
                  by_cases h21 :
                      e2.START.FORMULA = Formula.implication e.START.FORMULA v.FORMULA
                  · simp [h21] at hclass
                    obtain ⟨hmaj, hmin⟩ := hclass
                    subst hmaj; subst hmin
                    exact ⟨hhypf, Or.inr rfl⟩
                  · simp [h21] at hclass
            | cons e3 es3 => simp [hinc] at hclass


end DLDS.Flow.Routes
