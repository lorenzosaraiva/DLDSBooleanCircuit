import DLDS.Compression.Export.PastErasureDomain
import DLDS.Flow.OccurrenceCover.Flow.Tree
import DLDS.Flow.Routes.DependencyCoherence

 

section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Flow.GridCertificateSoundness
open DLDS.Compression.HorizontalCompressionInput DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding DLDS.Flow.FlowBranchingGridBridge
namespace DLDS.Compression.SharingDependencyCoherence
open DLDS.Flow.AuthorizedDependencyCoherence DLDS.Size.SharingFamily

def bodyΓ : Formula → Dep
  | .atom name => _root_.DLDS.Flow.normalizeDep (body (name.length-1)).dependencies
  | .implication (.atom name) (.atom _) =>
      _root_.DLDS.Flow.normalizeDep (DLDS.NaturalDeduction.Tree.elim (DLDS.Size.SharingFamily.atom (name.length-1)) (DLDS.Size.SharingFamily.atom (name.length-1) >> DLDS.Size.SharingFamily.atom (name.length-1+1))
        (.hyp (function (name.length-1))) (body (name.length-1))).dependencies
  | f => _root_.DLDS.Flow.normalizeDep [f]

@[simp] theorem body_atom (i : Nat) : bodyΓ (DLDS.Size.SharingFamily.atom i)=_root_.DLDS.Flow.normalizeDep (body i).dependencies := by
  simp [bodyΓ,DLDS.Size.SharingFamily.atom]
@[simp] theorem body_function (i : Nat) : bodyΓ (function i)=_root_.DLDS.Flow.normalizeDep [function i] := rfl
@[simp] theorem body_partial (i : Nat) : bodyΓ (DLDS.Size.SharingFamily.atom i >> DLDS.Size.SharingFamily.atom (i+1)) =
    _root_.DLDS.Flow.normalizeDep (DLDS.NaturalDeduction.Tree.elim (DLDS.Size.SharingFamily.atom i) (DLDS.Size.SharingFamily.atom i >> DLDS.Size.SharingFamily.atom (i+1)) (.hyp (function i)) (body i)).dependencies := by
  simp [bodyΓ,DLDS.Size.SharingFamily.atom]

/-- Each prefix level has its own syntactically prescribed dependency context.
Below the prefix, the body assignment is formula-based. -/
def prefixΓ : List Formula → DLDS.NaturalDeduction.Tree → Nat → Formula → Dep
  | [], _, _, f => bodyΓ f
  | a::xs, t, 0, _ => _root_.DLDS.Flow.normalizeDep (closeOver (a::xs) t).dependencies
  | _::xs, t, n+1, f => prefixΓ xs t n f

def Γ (k : Nat) (v : Vertex) : Dep :=
  prefixΓ (body k).dependencies (body k) v.LEVEL v.FORMULA

def Good : DLDS.NaturalDeduction.Tree → Nat → (Nat → Formula → Dep) → Prop
  | .hyp a, l, g => _root_.DLDS.Flow.normalizeDep [a]=g l a
  | .intro a b t, l, g =>
      depRemove (g (l+1) t.conclusion) a=g l (a >> b) ∧ Good t (l+1) g
  | .elim a b t u, l, g =>
      mergeDependencies (g (l+1) u.conclusion) (g (l+1) t.conclusion)=g l b ∧
      Good t (l+1) g ∧ Good u (l+1) g

theorem good_congr (t : DLDS.NaturalDeduction.Tree) (l : Nat) (g h : Nat → Formula → Dep)
    (same : ∀ n f, g (l+n) f=h (l+n) f) : Good t l g ↔ Good t l h := by
  induction t generalizing l with
  | hyp a => simpa [Good] using congrArg (fun x => _root_.DLDS.Flow.normalizeDep [a]=x) (same 0 a)
  | intro a b t ih =>
    have child : ∀ n f, g (l+1+n) f=h (l+1+n) f := by intro n f; simpa [Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using same (n+1) f
    simp only [Good,ih (l+1) child]
    rw [← same 1 t.conclusion,← show g l (a >> b)=h l (a >> b) from by simpa using same 0 (a >> b)]
  | elim a b t u iht ihu =>
    have child : ∀ n f, g (l+1+n) f=h (l+1+n) f := by intro n f; simpa [Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using same (n+1) f
    simp only [Good,iht (l+1) child,ihu (l+1) child]
    rw [← same 1 t.conclusion,← same 1 u.conclusion,← show g l b=h l b from by simpa using same 0 b]

theorem body_good (k l : Nat) : Good (body k) l (fun _ => bodyΓ) := by
  induction k generalizing l with
  | zero => rfl
  | succ k ih =>
    refine ⟨?_,⟨?_,?_,ih _⟩,ih _⟩
    · change mergeDependencies (bodyΓ (body k).conclusion) (bodyΓ (DLDS.Size.SharingFamily.atom k >> DLDS.Size.SharingFamily.atom (k+1))) = bodyΓ (DLDS.Size.SharingFamily.atom (k+1))
      rw [conclusion,body_atom,body_partial,body_atom]
      exact (normalize_dependencies_elim (DLDS.Size.SharingFamily.atom k) (DLDS.Size.SharingFamily.atom (k+1)) _ _).symm
    · change mergeDependencies (bodyΓ (body k).conclusion) (bodyΓ (function k)) = bodyΓ (DLDS.Size.SharingFamily.atom k >> DLDS.Size.SharingFamily.atom (k+1))
      rw [conclusion,body_atom,body_function,body_partial]
      exact (normalize_dependencies_elim (DLDS.Size.SharingFamily.atom k) (DLDS.Size.SharingFamily.atom k >> DLDS.Size.SharingFamily.atom (k+1)) (.hyp (function k)) (body k)).symm
    · exact (body_function k).symm

theorem prefix_root (k : Nat) (xs : List Formula) :
    prefixΓ xs (body k) 0 (closeOver xs (body k)).conclusion=_root_.DLDS.Flow.normalizeDep (closeOver xs (body k)).dependencies := by
  cases xs with
  | nil => simpa [prefixΓ,closeOver,conclusion] using body_atom k
  | cons a xs => rfl

theorem prefix_good (k : Nat) (xs : List Formula) :
    Good (closeOver xs (body k)) 0 (prefixΓ xs (body k)) := by
  induction xs with
  | nil => exact body_good k 0
  | cons a xs ih =>
    constructor
    · change depRemove (prefixΓ xs (body k) 0 (closeOver xs (body k)).conclusion) a = _
      rw [prefix_root]
      exact (normalize_dependencies_intro a _ _).symm
    · have shift (t : DLDS.NaturalDeduction.Tree) (g : Nat → Formula → Dep) (l : Nat) :
          Good t (l+1) (fun n f => if n=0 then [] else g (n-1) f) ↔ Good t l g := by
        induction t generalizing l with
        | hyp b => simp [Good]
        | intro b c t ih => simpa [Good,Nat.add_assoc] using and_congr Iff.rfl (ih (l+1))
        | elim b c t u iht ihu => simpa [Good,Nat.add_assoc] using and_congr Iff.rfl (and_congr (iht (l+1)) (ihu (l+1)))
      have eq := good_congr (closeOver xs (body k)) 1 (prefixΓ (a::xs) (body k))
        (fun n f => if n=0 then [] else prefixΓ xs (body k) (n-1) f) (by
          intro n f; simp [show 1+n=n+1 by omega,prefixΓ])
      exact eq.mpr ((shift _ _ 0).mpr ih)

theorem good_rule (t : DLDS.NaturalDeduction.Tree) (l next : Nat) (g : Nat → Formula → Dep)
    (h : Good t l g) (p : Ports t) :
    Computes (fun v => g v.LEVEL v.FORMULA) (placement t l next p)
      (((treeSpec t).rule p).map (placement t l next)) := by
  induction t generalizing l next with
  | hyp a => exact h
  | intro a b t ih =>
    cases p with
    | none => simpa [Computes,treeSpec,placement,Rule.map,Use.map,placement_root,encodeNDTreeAt,encodeNDTreeAt_root_formula,encodeNDTreeAt_root_level] using h.1
    | some p =>
      have prior := ih (l+1) (next+1) h.2 p
      cases hr : (treeSpec t).rule p <;> simpa [Computes,treeSpec,placement,Rule.map,Use.map,hr] using prior
  | elim a b t u iht ihu =>
    cases p with
    | none => simpa [Computes,treeSpec,placement,Rule.map,Use.map,placement_root,encodeNDTreeAt,encodeNDTreeAt_root_formula,encodeNDTreeAt_root_level] using h.1
    | some p => cases p with
      | inl p =>
        have prior := iht (l+1) (next+1) h.2.1 p
        cases hr : (treeSpec t).rule p <;> simpa [Computes,treeSpec,placement,Rule.map,Use.map,hr,Function.comp_def] using prior
      | inr p =>
        have prior := ihu (l+1) (encodeNDTreeAt t (l+1) (next+1)).next h.2.2 p
        cases hr : (treeSpec u).rule p <;> simpa [Computes,treeSpec,placement,Rule.map,Use.map,hr,Function.comp_def] using prior

theorem initial_coherent (k : Nat) : ProductionsCoherent (treeProductions (tree k)) (Γ k) := by
  intro e he
  obtain ⟨p,hp,rfl⟩ := List.mem_map.mp he
  exact good_rule (tree k) 0 1 _ (prefix_good k _) p

theorem identification_compatible (k : Nat) (u v : Vertex)
    (level : u.LEVEL=v.LEVEL) (formula : u.FORMULA=v.FORMULA) : Γ k u=Γ k v := by
  simp only [Γ,level,formula]


end DLDS.Compression.SharingDependencyCoherence

end
section
open DLDS.Flow.Semantic DLDS.Flow.Routes DLDS.Flow.ProductionFlow DLDS.Flow.ProductionRows DLDS.Flow.GridCertificateSoundness
open DLDS.Compression.HorizontalCompressionInput
namespace DLDS.Compression.CoherentQuotient

def Presented (d : Graph) (xs : ProductionEntries) : Prop :=
  ∀ e∈d.EDGES, ∃ v p, (v,p)∈xs ∧ ∃ u∈p.inputs, u.edge id v=e

theorem tree_presented (t : DLDS.NaturalDeduction.Tree) : Presented (ndTreeToGraph t) (treeProductions t) := by
  intro e he
  change e∈(encodeNDTreeAt t 0 1).edges at he
  rw [← placement_edges] at he
  obtain ⟨p,hp,he⟩ := List.mem_flatMap.mp he
  obtain ⟨u,hu,rfl⟩ := List.mem_map.mp he
  refine ⟨placement t 0 1 p,((treeSpec t).rule p).map (placement t 0 1),
    List.mem_map.mpr ⟨p,hp,rfl⟩,u.map (placement t 0 1),?_,rfl⟩
  rw [inputs_map]; exact List.mem_map.mpr ⟨u,hu,rfl⟩


theorem pair_mem (d : Graph) (v : Vertex) (m n : Use Vertex)
    (hm : m.edge id v∈Graph.neighborhood.incoming v d) (hn : n.edge id v∈Graph.neighborhood.incoming v d)
    (typed : m.port.FORMULA=n.port.FORMULA >> v.FORMULA) :
    (m.port,n.port)∈elimPairsAt d v := by
  have a := DLDS.Flow.OnGraph.incoming_start_pred d v _ hm
  have b := DLDS.Flow.OnGraph.incoming_start_pred d v _ hn
  apply List.mem_flatMap.mpr
  refine ⟨m.port,a,?_⟩
  apply List.mem_filterMap.mpr
  exact ⟨n.port,b,by simp [typed]⟩


end DLDS.Compression.CoherentQuotient

end
