import DLDS.Search.SelectorOracle


namespace DLDS.Search.CombinedOracle

open DLDS.Search.Circuit DLDS.Search.Circuit.Shared DLDS.Search.Circuit.Permitted
open DLDS.Flow.Circuit (component program indexedFailure)
open DLDS.Flow.Positions (positions)

/-- Keep the first input wires fixed and move the program's workspace past a reserved interval. -/
def relocate (inputs gap wire : Nat) : Nat := if wire < inputs then wire else wire + gap

def relocateInstruction (f : Nat → Nat) : Instruction → Instruction
  | .constant b => .constant b
  | .copy a => .copy (f a)
  | .neg a => .neg (f a)
  | .conj a b => .conj (f a) (f b)

/-- At any workspace boundary, relocation preserves whether a wire belongs to the available scope. -/
theorem relocate_lt {n k} (gap i : Nat) (base : n ≤ k) :
    relocate n gap i < k + gap ↔ i < k := by
  unfold relocate
  split <;> omega

/-- An instruction has the same value after renaming its operands on states agreeing in scope. -/
theorem relocate_value {n k gap} (base : n ≤ k) (op : Instruction) (x y : DLDS.Search.Circuit.Bits)
    (agree : ∀ i < k, y (relocate n gap i) = x i) :
    ((relocateInstruction (relocate n gap) op).resolve (k+gap)).value y = (op.resolve k).value x := by
  cases op with
  | constant => rfl
  | copy a | neg a =>
    by_cases ha : a < k <;> simp [relocateInstruction,Instruction.resolve,Step.value,relocate_lt _ _ base,ha,agree]
  | conj a b =>
    by_cases ha : a < k <;> by_cases hb : b < k <;>
      simp [relocateInstruction,Instruction.resolve,Step.value,relocate_lt _ _ base,ha,hb,agree]

/-- The renamed instruction list preserves the value at every original input and allocated work wire. -/
theorem relocate_run {n gap} (ops : List Instruction) (k : Nat) (base : n ≤ k)
    (x y : DLDS.Search.Circuit.Bits) (agree : ∀ i < k, y (relocate n gap i) = x i) :
    ∀ i < k + ops.length,
      Shared.run (k+gap) (ops.map (relocateInstruction (relocate n gap))) y (relocate n gap i) =
        Shared.run k ops x i := by
  induction ops generalizing k x y with
  | nil => simpa using agree
  | cons op ops ih =>
    intro i hi
    simp only [List.map_cons,run_cons]
    rw [show k + gap + 1 = (k+1) + gap by omega]
    apply ih (k+1) (by omega) _ _ _ i (by simp at hi; omega)
    intro w hw
    by_cases same : w = k
    · subst w
      rw [show relocate n gap k = k + gap by exact if_neg (Nat.not_lt.mpr base),
        Function.update_self,Function.update_self,relocate_value base op x y agree]
    · have earlier : w < k := by omega
      have moved := (relocate_lt gap w base).mpr earlier
      rw [Function.update_of_ne (Nat.ne_of_lt moved),Function.update_of_ne same,agree _ earlier]

/-- Append a compiled component with its input prefix fixed, reserving the extra inputs and prior code. -/
def onInputPrefix {n : Nat} (m : Nat) (c : Component n) : Component (n+m) where
  build code :=
    let result := c.build #[]
    let f := relocate n (m+code.size)
    (f result.1, code ++ result.2.map (relocateInstruction f))
  safe code := by
    refine ⟨by simp [Extends],?_⟩
    have h := (c.safe #[]).2
    simp only [Array.size_append,Array.size_map]
    unfold relocate
    split <;> omega

/-- Correctness on the original register transfers to any extension agreeing on those inputs. -/
theorem onInputPrefix_correct {n m} (c : Component n) (x y : DLDS.Search.Circuit.Bits) (b : Bool)
    (agree : ∀ i < n, y i = x i) (hc : c.Correct x b) :
    (onInputPrefix m c).Correct y b := by
  intro code
  let ops := (c.build #[]).2.toList
  let gap := m + code.size
  have initial (i : Nat) (hi : i < n) : memory (n+m) code y (relocate n gap i) = x i := by
    simp only [relocate,if_pos hi]
    exact ((assemble (n+m) code.toList).preserves_before y i (by omega)).trans (agree i hi)
  have eq := relocate_run (gap := gap) ops n le_rfl x (memory (n+m) code y) initial
    (c.build #[]).1 (by simpa [ops] using (c.safe #[]).2)
  change memory (n+m) (code ++ (c.build #[]).2.map _) y _ = b
  simpa only [memory, Array.toList_append, Array.toList_map,run_append,Array.length_toList,
    Nat.add_assoc,ops,gap] using eq.trans (hc #[])

def combinedComponent {F} (l : Layout F) (graph : Graph) (productionList : _root_.DLDS.Flow.ProductionList) {m}
    (reading : Component (l.inputs + m)) : Component (l.inputs + m) :=
  reading.or (onInputPrefix m (component l graph productionList))

def combinedProgram {F} (l : Layout F) (graph : Graph) (productionList : _root_.DLDS.Flow.ProductionList) {m}
    (reading : Component (l.inputs + m)) := (combinedComponent l graph productionList reading).program

/-- The target flips on either failure and all other wires are restored on the stated input. -/
theorem combined_oracle_xor {F} (l : Layout F) (graph : Graph) (productionList : _root_.DLDS.Flow.ProductionList) {m}
    (reading : Component (l.inputs+m)) (shape profiles fits index) (target : Bool)
    (sc : l.shapes.length ≤ 2 ^ l.shapeBits) (ic : (positions graph).length ≤ 2 ^ l.indexBits)
    (wc : ([] :: graphWords l.shapes[shape].graph).length ≤ 2 ^ l.wordBits)
    (support : ∀ v ∈ graph.NODES, ∃ i, l.basis i = v.FORMULA)
    (data : DLDS.Search.Circuit.Bits)
    (agree : ∀ i < l.inputs, data i = l.encode shape profiles fits index i)
    (failure : Bool) (hr : reading.Correct (cleanInput (n := l.inputs+m) data) failure) :
    eval (combinedProgram l graph productionList reading).oracle
        (inputTarget (combinedProgram l graph productionList reading) data target) =
      inputTarget (combinedProgram l graph productionList reading) data
        (target ^^ (failure || indexedFailure productionList graph
          (certificate l.shapes[shape].graph l.shapes[shape].keys profiles) index.val)) := by
  rw [program_xor]
  apply congrArg (fun answer => inputTarget (combinedProgram l graph productionList reading) data (target ^^ answer))
  apply Component.program_correct
  apply Component.combine_correct _ _ _ _ (fun _ _ _ => Expr.value_disj _ _ _) _ _ _ hr
  exact onInputPrefix_correct _ _ _ _ (fun i hi => by simp [cleanInput,show i < l.inputs+m by omega,agree i hi])
    (DLDS.Flow.Circuit.component_correct l graph productionList shape profiles fits index sc ic wc support)


end DLDS.Search.CombinedOracle
