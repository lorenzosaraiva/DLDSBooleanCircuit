import DLDS.NonHamiltonicity.RulesAlone.VertexOrder

/-!
The index of a position in a generated branch determines the inputs of its result vertex. This
gives an earlier matching input when two such vertices are siblings.
-/

namespace DLDS.NonHamiltonicity.RulesAlone
open NonHamiltonicity NonHamiltonicity.GraphProof NonHamiltonicity.Constructions.HamiltonianEncoding
open Compression Compression.HorizontalCompressionInput Compression.CompressionInvariant
open Flow Flow.Routes

def Input (g : Graph) (x : Vertex) (f : Formula) : Prop :=
  ∃ e ∈ Graph.neighborhood.incoming x g, e.START.FORMULA = f

def Profile (n : Nat) (i : Nat) (t : ProofTree) : Prop :=
  ∀ l num j, Input (encodedGraphAt t l num) (encodeNDTreeAt t l num).root (choices j (vertices 0)) ↔
    i < n ∧ j = i+1

inductive Shape (n : Nat) : ProofTree → Prop where
  | hyp (f : Formula) : Shape n (.hyp f)
  | elim {a b : Formula} {t u : ProofTree} (left : Shape n t) (right : Shape n u)
      (m : t.conclusion ≠ result) (r : u.conclusion ≠ result) : Shape n (.elim a b t u)
  | intro {i v : Nat} {t : ProofTree} (child : Shape n t) (prof : Profile n i t) :
      Shape n (.intro (position i v) result t)

variable {i v n j w : Nat} {f a : Formula} {t u : ProofTree}

theorem input_pair (l num : Nat) :
    Input (encodedGraphAt (.elim a f t u) l num) (encodeNDTreeAt (.elim a f t u) l num).root
      (choices j (vertices 0)) ↔
    t.conclusion = choices j (vertices 0) ∨ u.conclusion = choices j (vertices 0) := by
  unfold Input encodedGraphAt
  rw [encodeNDTreeAt_elim_root_incoming]
  simp only [List.mem_cons,exists_eq_or_imp,
    encodeNDTreeAt_root_formula]
  simp

theorem cases_profile (small : i < n) (vs : List Nat) (br : Nat → ProofTree) (p : ProofTree)
    (eq : p.conclusion = choices (i+1) vs) : Profile n i (applyCases (i+1) vs p br) := by
  induction vs generalizing p with
  | nil =>
    intro l num j
    rw [applyCases,input_pair,eq]
    constructor
    · rintro (h|h)
      · exact ⟨small,(choices_injective (k:=0) h).1.symm⟩
      · cases h
    · rintro ⟨_,rfl⟩;exact .inl rfl
  | cons a as ih => exact ih _ rfl

theorem cases_shape (i k : Nat) (br : Nat → ProofTree)
    (each : ∀ v, Shape n (br v) ∧ (br v).conclusion ≠ result) (p : ProofTree)
    (prior : Shape n p) (eq : p.conclusion = choices i (vertices k)) :
    Shape n (applyCases i (vertices k) p br) := by
  induction k generalizing p with
  | zero => exact .elim prior (.hyp _) (by rw [eq];exact choices_ne_result _ _) (totality_ne_result _)
  | succ k ih =>
    rw [vertices,applyCases]
    exact ih _ (.elim prior (each _).1 (by rw [eq];exact choices_ne_result _ _) (each _).2) rfl

theorem obstruction_shape : Shape n (obstruction i v j w) :=
  .elim (.hyp _) (.hyp _) (by intro h;cases h) (position_ne_result _ _)

theorem shape_branch (e : Nat → Nat → Bool) (n fuel : Nat) (xs : List Nat) (u : Nat)
    (len : xs.length+fuel+1=n) : Shape n (branch e n fuel xs u) := by
  induction fuel generalizing xs u with
  | zero =>
    rw [branch,PathGraph.closing]
    refine .intro (.elim obstruction_shape (.elim (.hyp _) (.hyp _)
      (by intro h;cases h) (position_ne_result _ _)) (by intro h;cases h) (position_ne_result _ _)) ?_
    intro l num j
    rw [input_pair]
    constructor
    · rintro (h|h)
      · exact (position_imp_ne_choices _ _ _ _ _ h).elim
      · exact (position_ne_choices _ _ _ _ h).elim
    · omega
  | succ k ih =>
    rw [branch]
    apply Shape.intro _ (cases_profile (by omega) _ _ _ rfl)
    apply cases_shape _ _ _ _ _ (.hyp _) rfl
    intro v
    split
    · exact ⟨obstruction_shape,by intro h;cases h⟩
    · split
      · exact ⟨ih _ _ (by simp;omega),by rw [branch_conclusion _ _ _ _ _ (by simp;omega)];intro h;cases h⟩
      · exact ⟨obstruction_shape,by intro h;cases h⟩

theorem shape_body (e : Nat → Nat → Bool) (n : Nat) (pos : 0 < n) : Shape n (body e n) :=
  cases_shape _ _ _ (fun v => ⟨shape_branch e n _ [] v (by simp;omega),
    by rw [branch_conclusion _ _ _ _ _ (by simp;omega)];intro h;cases h⟩) _ (.hyp _) rfl

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open NonHamiltonicity NonHamiltonicity.GraphProof NonHamiltonicity.Constructions.HamiltonianEncoding
open Compression Compression.HorizontalCompressionInput Compression.CompressionInvariant
open Flow Flow.Routes

def Indexed (n k : Nat) (g : Graph) : Prop :=
  ∀ e ∈ g.EDGES, k < e.START.LEVEL → e.START.FORMULA = result →
    ∀ i v, e.END.FORMULA = position i v >> result →
    ∀ j, Input g e.START (choices j (vertices 0)) ↔ i < n ∧ j = i+1

variable {n k : Nat} {t : ProofTree}

theorem Shape.index (shape : Shape n t) (l num cut : Nat) :
    Indexed n cut (encodedGraphAt t l num) := by
  induction shape generalizing l num with
  | hyp => intro e he;cases he
  | @intro i v t child prof ih =>
    intro e he ht res j w eq f
    rcases List.mem_cons.mp he with rfl|m
    · change position i v >> result = position j w >> result at eq
      obtain ⟨rfl,rfl⟩ := (position_eq_position ..).mp (Formula.implication.inj eq).1
      have root := encodeNDTreeAt_root_mem_nodes t (l+1) (num+1)
      change Input _ (encodeNDTreeAt t (l+1) (num+1)).root _ ↔ _
      unfold Input
      rw [encodeNDTreeAt_intro_child_incoming _ _ _ _ _ root]
      exact prof _ _ _
    · unfold Input
      rw [encodeNDTreeAt_intro_child_incoming _ _ _ _ _ (encodeNDTreeAt_edges_attached _ _ _ _ m).1]
      exact ih _ _ _ m ht res _ _ eq _
  | @elim a b t u _ _ left right ihl ihr =>
    intro e he ht res j w eq f
    change e ∈ (encodeNDTreeAt _ _ _).edges at he
    simp only [encodeNDTreeAt,List.mem_cons,List.mem_append] at he
    rcases he with rfl|rfl|m|m
    · exact (left ((encodeNDTreeAt_root_formula ..).symm.trans res)).elim
    · exact (right ((encodeNDTreeAt_root_formula ..).symm.trans res)).elim
    · unfold Input
      rw [encodeNDTreeAt_elim_major_incoming _ _ _ _ _ _ (encodeNDTreeAt_edges_attached _ _ _ _ m).1]
      exact ihl _ _ _ m ht res _ _ eq _
    · unfold Input
      rw [encodeNDTreeAt_elim_minor_incoming _ _ _ _ _ _ (encodeNDTreeAt_edges_attached _ _ _ _ m).1]
      exact ihr _ _ _ m ht res _ _ eq _

theorem Shape.closure (shape : Shape n t) (ctx : List Formula) (l num : Nat) :
    Indexed n (l+ctx.length) (encodedGraphAt (closeOver ctx t) l num) := by
  induction ctx generalizing l num with
  | nil => exact shape.index _ _ _
  | cons a xs ih =>
    intro e he ht res i v eq j
    rw [List.length_cons] at ht
    rcases List.mem_cons.mp he with rfl|m
    · change l+(xs.length+1) < (encodeNDTreeAt _ (l+1) (num+1)).root.LEVEL at ht
      rw [encodeNDTreeAt_root_level] at ht;omega
    · unfold Input
      rw [closeOver,encodeNDTreeAt_intro_child_incoming _ _ _ _ _ (encodeNDTreeAt_edges_attached _ _ _ _ m).1]
      exact ih _ _ _ m (by omega) res _ _ eq _

theorem source_index (src : GeneratedFamily t) :
    ∃ n k, Scheme t n k ∧ Indexed n k (ndTreeToGraph t) ∧ Labelled (ndTreeToGraph t) k := by
  have h := src
  obtain ⟨g,dec,_,kind⟩ := h
  have pos : 0 < g.n := by have := g.atLeastThree;omega
  have syn := syntax_body (@adjacency g dec) g.n pos
  have ports := open_body (@adjacency g dec) g.n
  have shape := shape_body (@adjacency g dec) g.n pos
  have enough (ctx : List Formula) (eq : t = closeOver ctx (body (@adjacency g dec) g.n)) :
      ∃ n k, Scheme t n k ∧ Indexed n k (ndTreeToGraph t) ∧ Labelled (ndTreeToGraph t) k := by
    refine ⟨g.n,ctx.length,⟨src,ctx,_,eq,rfl,syn⟩,?_⟩
    rw [eq]
    refine ⟨?_,fun e he hi _ => open_labels ports ctx 0 1 _ he (by omega)⟩
    simpa only [Nat.zero_add] using shape.closure ctx 0 1
  rcases kind with eq|eq|eq <;> exact enough _ eq

end DLDS.NonHamiltonicity.RulesAlone

namespace DLDS.NonHamiltonicity.RulesAlone
open NonHamiltonicity NonHamiltonicity.GraphProof NonHamiltonicity.Constructions.HamiltonianEncoding
open Compression Compression.HorizontalCompressionInput Compression.CompressionInvariant
open Flow Flow.Routes Flow.Semantic

theorem end_ge {t : ProofTree} {l num : Nat} {e : Deduction}
    (he : e ∈ (encodeNDTreeAt t l num).edges) : l ≤ e.END.LEVEL :=
  encoded_nodes_level_lower _ _ _ _ (encodeNDTreeAt_edges_attached _ _ _ _ he).2

theorem children_lt (t : ProofTree) (l num : Nat) (e i : Deduction)
    (he : e ∈ (encodeNDTreeAt t l num).edges) (hi : i ∈ (encodeNDTreeAt t l num).edges)
    (level : e.END.LEVEL = i.END.LEVEL) (lt : e.END.NUMBER < i.END.NUMBER) :
    e.START.NUMBER < i.START.NUMBER := by
  induction t generalizing l num with
  | hyp => cases he
  | intro a b t ih =>
    rcases List.mem_cons.mp he with eq|he <;> rcases List.mem_cons.mp hi with eq'|hi
    · rw [eq,eq'] at lt;exact (Nat.lt_irrefl _ lt).elim
    · rw [eq] at level;change l = _ at level; have := end_ge hi; omega
    · rw [eq'] at level;change _ = l at level; have := end_ge he; omega
    · exact ih _ _ he hi
  | elim a b t u ihl ihr =>
    simp only [encodeNDTreeAt,List.mem_cons,List.mem_append] at he hi
    rcases he with eq|eq|he|he <;> rcases hi with eq'|eq'|hi|hi
    all_goals first
      | solve | rw [eq,eq'] at lt; exact (Nat.lt_irrefl num lt).elim
      | solve | rw [eq] at level;change l = _ at level;have := end_ge hi;omega
      | solve | rw [eq'] at level;change _ = l at level;have := end_ge he;omega
      | solve | exact ihl _ _ he hi
      | solve | exact ihr _ _ he hi
      | skip
    all_goals
      have b1 := encodeNDTreeAt_edge_start_number_bounds he
      have b2 := encodeNDTreeAt_edge_start_number_bounds hi
      have b3 := encodeNDTreeAt_edge_end_number_bounds he
      have b4 := encodeNDTreeAt_edge_end_number_bounds hi
      simp only [encodeNDTreeAt_next] at b1 b2 b3 b4
      omega

variable {n k : Nat} {t : ProofTree} {g : Graph} {x y : Vertex} {e i : Deduction}

theorem Feeds.at_result {f : Formula} (h : Feeds n f result) (key : Core n f) :
    ∃ j, f = choices j (vertices 0) := by
  generalize eq : result = z at h
  cases h with
  | last => exact ⟨_,rfl⟩
  | closing =>
    rcases key with bad|⟨_,_,le,same⟩|⟨_,_,bad⟩
    · cases bad
    · have := (position_eq_position ..).mp (Formula.implication.inj same).1;omega
    · exact (position_imp_ne_choices _ _ _ _ _ bad).elim
  | copied =>
    rcases key with bad|⟨_,_,_,same⟩|⟨_,_,bad⟩
    · exact (position_ne_result _ _ bad).elim
    · cases same
    · exact (position_ne_choices _ _ _ _ bad).elim
  | intro => cases eq
  | side | more => exact (result_ne_choices _ _ eq).elim

theorem Indexed.sibling (index : Indexed n k (ndTreeToGraph t)) (sc : Scheme t n k)
    {r : Deduction} (he : e ∈ (ndTreeToGraph t).EDGES) (hr : r ∈ (ndTreeToGraph t).EDGES)
    (hi : i ∈ (ndTreeToGraph t).EDGES) (dest : i.END = r.START)
    (low : k < e.START.LEVEL) (level : e.START.LEVEL = r.START.LEVEL)
    (order : e.START.NUMBER < r.START.NUMBER)
    (qe : e.START.FORMULA = result) (qr : r.START.FORMULA = result)
    (der : r.START.HYPOTHESIS = false) (same : e.END.FORMULA = r.END.FORMULA)
    (ci : Core n i.START.FORMULA) (no : i.START.HYPOTHESIS = false) :
    ∃ j ∈ (ndTreeToGraph t).EDGES, j.END = e.START ∧ j.START.FORMULA = i.START.FORMULA ∧
      j.START.NUMBER < i.START.NUMBER := by
  have lev := encodeNDTreeAt_edges_leveled t 0 1 i hi
  rw [dest] at lev
  obtain ⟨b,v,_,where'⟩ := (sc.initial.uses r hr (by omega) der).sided qr
  have edge := sc.initial.uses i hi (by omega) no
  rw [dest,qr] at edge
  obtain ⟨m,form⟩ := edge.at_result ci
  have profile := (index r hr (by omega) qr b v where' m).mp
    ⟨i,mem_incoming_of_mem_edges_end_eq _ _ hi dest,form⟩
  obtain ⟨j,hj,sj⟩ := (index e he low qe b v (same.trans where') m).mpr profile
  have src := mem_incoming_end_eq _ _ hj
  have mem := mem_incoming_mem_edges _ _ hj
  exact ⟨_,mem,src,sj.trans form.symm,children_lt t 0 1 _ _ mem hi
    (by rw [src,dest,level]) (by rw [src,dest];exact order)⟩

end DLDS.NonHamiltonicity.RulesAlone
