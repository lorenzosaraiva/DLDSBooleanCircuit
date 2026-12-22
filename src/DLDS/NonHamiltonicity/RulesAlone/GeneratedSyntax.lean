import DLDS.NonHamiltonicity.RulesAlone.PendingOrder

/-!
The case splits and obstruction proofs determine the possible consumers of each derived
formula. The resulting grammar describes all three trees below their outer introductions.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open NonHamiltonicity NonHamiltonicity.GraphProof NonHamiltonicity.Constructions.HamiltonianEncoding
open Compression Compression.HorizontalCompressionInput

inductive Feeds (n : Nat) : Formula → Formula → Prop where
  | intro (i v : Nat) (le : i ≤ n) (pos : 1 ≤ v) :
      Feeds n result (position i v >> result)
  | side (i j : Nat) (le : i ≤ n) (lt : j < n) :
      Feeds n (position i (j+1) >> result) (choices i (vertices j))
  | more (i j : Nat) :
      Feeds n (choices i (vertices (j+1))) (choices i (vertices j))
  | last (i : Nat) : Feeds n (choices i (vertices 0)) result
  | closing (v : Nat) : Feeds n (position (n+1) v >> result) result
  | copied (v : Nat) : Feeds n (position (n+1) v) result

theorem choices_injective {i k j l : Nat} (h : choices i (vertices k) = choices j (vertices l)) :
    i = j ∧ k = l := by
  have same := choices_length h
  subst l
  refine ⟨?_,rfl⟩
  cases k with
  | zero =>
    have eq : totality i = totality j := (Formula.implication.inj h).1
    change Formula.atom _ = Formula.atom _ at eq
    simp only [HamiltonianContext.Positional.canonicalNames,HamiltonianContext.Positional.encodeTag_injective.eq_iff,Formula.atom.injEq] at eq;simpa using eq
  | succ k =>
    exact ((position_eq_position ..).mp (Formula.implication.inj (Formula.implication.inj h).1).1).1

theorem Feeds.determined {n : Nat} {a b c : Formula} (h : Feeds n a b) (p : Feeds n a c)
    (ne : a ≠ result) : b = c := by
  generalize source : a = d at p
  cases h <;> cases p
  all_goals first
    | contradiction | rfl
    | solve | have := choices_injective source; simp_all
    | solve | have := (position_eq_position ..).mp (Formula.implication.inj source).1
              obtain ⟨h₁,h₂⟩ := this; simp_all <;> omega
    | solve | simp at source

def BranchEdge (n : Nat) (t : ProofTree) (f : Formula) : Prop :=
  (∃ a, t = .hyp a) ∨ Feeds n t.conclusion f

def Offers (n : Nat) (t : ProofTree) (a : Formula) : Prop :=
  ∀ i k, k < n → t.conclusion = choices i (vertices k) → a = position i (k+1) >> result

inductive SyntaxTree (n : Nat) : ProofTree → Prop where
  | hyp {a} (ok : Leaf n a) : SyntaxTree n (.hyp a)
  | intro {i v t} (child : SyntaxTree n t) (eq : t.conclusion = result)
      (le : i ≤ n) (pos : 1 ≤ v) : SyntaxTree n (.intro (position i v) result t)
  | elim {a b t u} (left : SyntaxTree n t) (right : SyntaxTree n u)
      (major : BranchEdge n t b) (minor : BranchEdge n u b)
      (side : Offers n (.elim a b t u) u.conclusion) : SyntaxTree n (.elim a b t u)

variable {n i j v w : Nat}

theorem obstruction_syntax (bound : i ≤ n) : SyntaxTree n (obstruction i v j w) := by
  exact .elim (.hyp (.forbidden i v j w)) (.hyp (.atom i v bound))
    (.inl ⟨_,rfl⟩) (.inl ⟨_,rfl⟩) (fun _ _ _ eq => (position_imp_ne_choices _ _ _ _ _ eq).elim)

theorem syntax_cases (i n k : Nat) (le : i ≤ n) (small : k ≤ n) (b : Nat → ProofTree)
    (hb : ∀ v, 1 ≤ v → v ≤ n → SyntaxTree n (b v) ∧ (b v).conclusion = position i v >> result)
    (p : ProofTree) (hp : SyntaxTree n p) (eq : p.conclusion = choices i (vertices k)) :
    SyntaxTree n (applyCases i (vertices k) p b) := by
  induction k generalizing p with
  | zero =>
    exact .elim hp (.hyp (.total i)) (.inr (by rw [eq]; exact .last i))
      (.inl ⟨_,rfl⟩) (fun _ _ _ bad => (result_ne_choices _ _ bad).elim)
  | succ k ih =>
    obtain ⟨child,resultHead⟩ := hb (k+1) (by omega) small
    rw [vertices,applyCases]
    refine ih (by omega) _ (.elim hp child (.inr (by rw [eq];exact .more _ _))
      (.inr (by rw [resultHead];exact .side _ _ le (by omega))) ?_) rfl
    intro r l _ e
    obtain ⟨rfl,rfl⟩ := choices_injective (i:=i) (k:=k) e
    exact resultHead

theorem syntax_all (le : i ≤ n) (b : Nat → ProofTree)
    (hb : ∀ v, 1 ≤ v → v ≤ n → SyntaxTree n (b v) ∧ (b v).conclusion = position i v >> result) :
    SyntaxTree n (caseTree i (vertices n) b) :=
  syntax_cases i n n le le_rfl b hb _ (.hyp (.allCases i)) rfl

theorem syntax_branch (e : Nat → Nat → Bool) (n : Nat) (pos : 1 ≤ n) (fuel : Nat)
    (xs : List Nat) (u : Nat) (p : 1 ≤ u) (len : xs.length+fuel+1=n) :
    SyntaxTree n (branch e n fuel xs u) := by
  induction fuel generalizing xs u with
  | zero =>
    exact .intro (.elim (obstruction_syntax le_rfl)
      (.elim (.hyp (.copy _)) (.hyp (.atom 1 _ pos)) (.inl ⟨_,rfl⟩) (.inl ⟨_,rfl⟩)
        (fun _ _ _ eq => (position_ne_choices _ _ _ _ eq).elim))
      (.inr (.closing _)) (.inr (.copied _)) (fun _ _ _ eq => (result_ne_choices _ _ eq).elim)) rfl le_rfl p
  | succ k ih =>
    rw [branch]
    refine .intro (syntax_all (by omega) _ ?_) (caseTree_conclusion ..) (by omega) p
    intro v pv _
    split
    · rename_i mem
      have lt := List.idxOf_lt_length_of_mem mem
      simp only [List.length_append,List.length_singleton] at lt
      exact ⟨obstruction_syntax (by omega),rfl⟩
    · split
      · exact ⟨ih _ _ pv (by simp;omega),by
          rw [branch_conclusion e n k _ _ (by simp;omega),List.length_append,List.length_singleton]⟩
      · exact ⟨obstruction_syntax (by omega),rfl⟩

theorem syntax_body (e : Nat → Nat → Bool) (n : Nat) (pos : 1 ≤ n) : SyntaxTree n (body e n) :=
  syntax_all pos _ (fun v pv _ => ⟨syntax_branch e n pos _ [] v pv (by simp;omega),
    branch_conclusion e n _ [] v (by simp;omega)⟩)

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open NonHamiltonicity NonHamiltonicity.GraphProof NonHamiltonicity.Constructions.HamiltonianEncoding
open Compression Compression.HorizontalCompressionInput

def Partners (n : Nat) (x : Vertex) (es : List Deduction) : Prop :=
  ∀ i j, j < n → x.FORMULA = choices i (vertices j) →
    ∃ e ∈ es, e.END = x ∧ e.START.FORMULA = position i (j+1) >> result

structure Grammar (n cut : Nat) (xs : List Vertex) (es : List Deduction) : Prop where
  uses : ∀ e ∈ es, cut < e.START.LEVEL → e.START.HYPOTHESIS = false →
    Feeds n e.START.FORMULA e.END.FORMULA
  parts : ∀ x ∈ xs, cut ≤ x.LEVEL → Partners n x es

variable {n cut l num : Nat} {x : Vertex} {es fs : List Deduction} {b : ProofTree} {a : Formula}

theorem Partners.more (part : Partners n x es) (more : es ⊆ fs) : Partners n x fs := by
  intro i j lt eq
  obtain ⟨e,he,p⟩ := part i j lt eq
  exact ⟨_,more he,p⟩

theorem BranchEdge.follows (h : BranchEdge n b a)
    (no : (encodeNDTreeAt b l num).root.HYPOTHESIS = false) :
    Feeds n (encodeNDTreeAt b l num).root.FORMULA a := by
  rw [encodeNDTreeAt_root_formula]
  rcases h with ⟨_,rfl⟩|good
  · contradiction
  · exact good

theorem SyntaxTree.graph (h : SyntaxTree n b) (cut l num : Nat) :
    Grammar n cut (encodeNDTreeAt b l num).nodes (encodeNDTreeAt b l num).edges := by
  induction h generalizing l num with
  | @hyp a leaf =>
    constructor
    · intro e he; cases he
    · intro x hx _ i j lt eq
      obtain rfl := List.mem_singleton.mp hx
      exact (apart leaf (.part _ _ lt) eq).elim
  | @intro i v t _ eq le pos ih =>
    have child := ih (l+1) (num+1)
    constructor
    · intro e he ht no
      rcases List.mem_cons.mp he with rfl|mem
      · change Feeds n (encodeNDTreeAt t (l+1) (num+1)).root.FORMULA (position i v >> result)
        rw [encodeNDTreeAt_root_formula,eq]
        exact .intro _ _ le pos
      · exact child.uses _ mem ht no
    · intro x hx hi
      rcases List.mem_cons.mp hx with rfl|mem
      · exact fun _ _ _ bad => (position_imp_ne_choices _ _ _ _ _ bad).elim
      · exact (child.parts _ mem hi).more (fun _ m => List.mem_cons_of_mem _ m)
  | @elim a b t u _ _ major minor side ihl ihr =>
    have left := ihl (l+1) (num+1)
    have right := ihr (l+1) (encodeNDTreeAt t (l+1) (num+1)).next
    constructor
    · intro e he ht no
      simp only [encodeNDTreeAt,List.mem_cons,List.mem_append] at he
      rcases he with rfl|rfl|m|m
      · exact major.follows no
      · exact minor.follows no
      · exact left.uses _ m ht no
      · exact right.uses _ m ht no
    · intro x hx hi
      simp only [encodeNDTreeAt,List.mem_cons,List.mem_append] at hx
      rcases hx with rfl|m|m
      · intro i j lt eq
        refine ⟨_,List.mem_cons_of_mem _ List.mem_cons_self,rfl,?_⟩
        exact (encodeNDTreeAt_root_formula ..).trans (side i j lt eq)
      · exact (left.parts _ m hi).more fun _ r =>
          List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_append_left _ r))
      · exact (right.parts _ m hi).more fun _ r =>
          List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_append_right _ r))

theorem SyntaxTree.closed (h : SyntaxTree n b) (ctx : List Formula) (l num : Nat) :
    Grammar n (l+ctx.length) (encodeNDTreeAt (closeOver ctx b) l num).nodes
      (encodeNDTreeAt (closeOver ctx b) l num).edges := by
  induction ctx generalizing l num with
  | nil => exact h.graph _ _ _
  | cons a xs ih =>
    have keep := ih (l+1) (num+1)
    rw [List.length_cons,show l+(xs.length+1) = l+1+xs.length by omega]
    constructor
    · intro e he ht
      rcases List.mem_cons.mp he with rfl|m
      · change l+1+xs.length < (encodeNDTreeAt _ (l+1) (num+1)).root.LEVEL at ht
        rw [encodeNDTreeAt_root_level] at ht; omega
      · exact keep.uses _ m ht
    · intro x hx hi
      rcases List.mem_cons.mp hx with rfl|m
      · change l+1+xs.length ≤ l at hi;omega
      · exact (keep.parts _ m hi).more (fun _ m => List.mem_cons_of_mem _ m)

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open NonHamiltonicity NonHamiltonicity.GraphProof NonHamiltonicity.Constructions.HamiltonianEncoding
open Compression Compression.HorizontalCompressionInput Compression.Fusion Compression.SharingFamily
open Flow

def Scheme (t : ProofTree) (n k : Nat) : Prop :=
  GeneratedFamily t ∧ ∃ ctx b, t = closeOver ctx b ∧ ctx.length = k ∧ SyntaxTree n b

variable {t : ProofTree} {n k : Nat} {s : State} {x y u v : Vertex} {e i : Deduction}

theorem Scheme.initial (sc : Scheme t n k) :
    Grammar n k (ndTreeToGraph t).NODES (ndTreeToGraph t).EDGES := by
  obtain ⟨_,ctx,b,rfl,rfl,syn⟩ := sc
  simpa only [Nat.zero_add] using syn.closed ctx 0 1

theorem Scheme.level (sc : Scheme t n k) (past : Reach t s)
    (mem : (u,v) ∈ pending .mue s.graph) : k < u.LEVEL := by
  obtain ⟨hu,hv,ne,lev,_⟩ := pending_pair _ _ _ _ mem
  obtain ⟨wf,cl,_⟩ := generated_tree_properties sc.1
  obtain ⟨_,ctx,b,eq,rfl,_⟩ := sc
  have f := frame_of_reach eq wf cl past
  by_contra! h
  subst t
  exact ne (unique_spine ctx b 0 1 u v (f.retained.node _ hu h)
    (f.retained.node _ hv (by omega)) lev (by omega))

structure Layout (n k : Nat) (g : Graph) : Prop where
  uses : ∀ e ∈ g.EDGES, k < e.START.LEVEL → e.START.HYPOTHESIS = false →
    Feeds n e.START.FORMULA e.END.FORMULA
  parts : ∀ x ∈ g.NODES, k ≤ x.LEVEL → x.HYPOTHESIS = false → Partners n x g.EDGES

theorem Scheme.grammar (sc : Scheme t n k) (past : Reach t s) :
    Layout n k s.graph := by
  obtain ⟨wf,cl,ctx,b,eq,_⟩ := generated_tree_properties sc.1
  obtain ⟨f,c⟩ := (frame_of_reach eq wf cl past).incidence
  constructor
  · intro e he high flag
    obtain ⟨i,hi,source,dest⟩ := c.back _ he
    rw [source,c.level] at high
    rw [source] at flag
    rw [source,dest,c.form,c.form]
    exact sc.initial.uses _ hi high (Bool.eq_false_iff.mpr
      (fun hyp => Bool.false_ne_true (flag.symm.trans (c.hyp _ hyp))))
  · intro x hx high no j l lt form
    have derived : x.HYPOTHESIS ≠ true := by simp [no]
    obtain ⟨e,he,endAt⟩ := ((family_sources sc.1 past).covered _ hx).resolve_left derived
    obtain ⟨i,hi,_,dest⟩ := c.back _ he
    have same := endAt.symm.trans dest
    rw [same,c.form] at form
    rw [same,c.level] at high
    obtain ⟨z,hz,finish,src⟩ := sc.initial.parts _ (encodeNDTreeAt_edges_attached t 0 1 _ hi).2 high _ _ lt form
    obtain ⟨i',hit,⟨start,stop⟩,_⟩ := c.forth _ hz
    exact ⟨_,hit,by rw [stop,finish,← same],by rw [start,c.form,src]⟩

end DLDS.NonHamiltonicity.RulesAlone
