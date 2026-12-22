import DLDS.NonHamiltonicity.CoveringProof.CaseProof
import DLDS.Size.Limits.WitnessSize.Sequents

 

namespace DLDS.NonHamiltonicity.GraphProof.WitnessSize
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.Covering DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.Encoding.StoredPayload DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding

def needed (palette Γ : List Formula) := palette.filter fun f => decide (f∈Γ)
theorem needed_mem {a palette Γ} : a∈needed palette Γ ↔ a∈palette ∧ a∈Γ := by simp [needed]

def lemmaFormula (palette : List Formula) (l : Line) := chain (needed palette l.context) l.conclusion
def premises (palette : List Formula) (ls : List Line) := ls.reverse.map (lemmaFormula palette)
def formulaBudget (L F : Nat) := F+L*(F+1)
def cutWeight (L F : Nat) := 1+2*formulaBudget L F
def lineBudget (L : Nat) := 3+5*L

theorem chain_weight {F : Nat} (xs : List Formula) (b : Formula) (head : formulaWeight b≤F)
    (cap : ∀a∈xs,formulaWeight a≤F) : formulaWeight (chain xs b)≤F+xs.length*(F+1) := by
  induction xs with
  | nil => simpa [chain] using head
  | cons a xs ih =>
    have c := cap a List.mem_cons_self
    have rem := ih (fun f hf => cap f (List.mem_cons_of_mem _ hf))
    change 1+formulaWeight a+formulaWeight (chain xs b)≤_
    rw [List.length_cons,Nat.add_mul,one_mul];omega

theorem lemma_weight {F} (p : List Formula) (l : Line) (cap : ∀a∈p,formulaWeight a≤F) (head : l.conclusion∈p) :
    formulaWeight (lemmaFormula p l)≤formulaBudget p.length F := by
  have h := chain_weight (needed p l.context) l.conclusion (cap _ head) (fun a ha => cap a (needed_mem.mp ha).1)
  exact h.trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ (List.length_filter_le ..)) _)

theorem close_formula {Γ B t b} (xs : List Formula) (h : Checked (xs++Γ) B t b)
    (wt : formulaWeight (chain xs b)≤B) : Checked Γ B (closeOver xs t) (chain xs b) := by
  refine ⟨closeOver_wellFormed _ _ h.formed,?_,?_,fit_close _ _ _ h.weights (by rwa [h.conclusion])⟩
  · rw [closeOver_conclusion,curry_eq_chain,h.conclusion]
  · intro f hf
    obtain ⟨mem,out⟩ := (mem_closeOver_dependencies _ _ f).mp hf
    exact (List.mem_append.mp (h.uses f mem)).resolve_left out

def supply (b : Formula) : List Formula → DLDS.NaturalDeduction.Tree → DLDS.NaturalDeduction.Tree
  | [], t => t
  | a::xs,t => supply b xs (.elim a (chain xs b) t (.hyp a))

theorem supply_checked {Γ B b} (xs : List Formula) (t : DLDS.NaturalDeduction.Tree) (h : Checked Γ B t (chain xs b))
    (inputs : ∀a∈xs,Available Γ B a) : Checked Γ B (supply b xs t) b := by
  induction xs generalizing t with
  | nil => exact h
  | cons a xs ih =>
    exact ih _ (h.elim (.hyp (inputs a List.mem_cons_self))) (fun f hf => inputs f (List.mem_cons_of_mem _ hf))

theorem supply_nodes (b : Formula) (xs : List Formula) (t : DLDS.NaturalDeduction.Tree) :
    (supply b xs t).nodeCount=t.nodeCount+2*xs.length := by
  induction xs generalizing t with
  | nil => simp [supply]
  | cons a xs ih => simp only [supply,ih,DLDS.NaturalDeduction.Tree.nodeCount,List.length_cons];omega

def readLine (p : List Formula) (l : Line) := supply l.conclusion (needed p l.context) (.hyp (lemmaFormula p l))

theorem read_checked {p ls l Γ F} (cap : ∀a∈p,formulaWeight a≤F) (present : l∈ls)
    (inPalette : l.conclusion∈p) (environment : premises p ls⊆Γ) (args : needed p l.context⊆Γ) :
    Checked Γ (cutWeight p.length F) (readLine p l) l.conclusion := by
  have low : F≤formulaBudget p.length F := Nat.le_add_right .. 
  have high : formulaBudget p.length F≤cutWeight p.length F := by unfold cutWeight;omega
  apply supply_checked
  · apply Checked.hyp; constructor
    · exact environment (List.mem_map.mpr ⟨l,List.mem_reverse.mpr present,rfl⟩)
    · exact (lemma_weight p l cap inPalette).trans high
  · intro a ha; exact ⟨args ha,(cap a (needed_mem.mp ha).1).trans (low.trans high)⟩

theorem read_nodes (p : List Formula) (l : Line) : (readLine p l).nodeCount≤1+2*p.length := by
  rw [readLine,supply_nodes];change 1+2*(needed p l.context).length≤_
  have h : (needed p l.context).length≤p.length := List.length_filter_le ..
  omega


/-- Natural-deduction premises can use a smaller subset of the displayed assumptions. -/
inductive ContextStep (ls : List Line) : List Formula → Formula → Prop where
  | hyp {Γ a} : a∈Γ → ContextStep ls Γ a
  | intro {Γ a b u} : u∈ls → u.conclusion=b → u.context⊆a::Γ → ContextStep ls Γ (a >> b)
  | elim {Γ a b u v} : u∈ls → v∈ls → u.conclusion=(a >> b) → v.conclusion=a →
      u.context⊆Γ → v.context⊆Γ → ContextStep ls Γ b

inductive ContextProof : List Line → Prop where
  | nil : ContextProof []
  | snoc {ls l} : ContextProof ls → ContextStep ls l.context l.conclusion → ContextProof (ls++[l])


theorem context_lemma {p ls l F} (cap : ∀a∈p,formulaWeight a≤F) (members : ∀s∈ls,s.conclusion∈p) (out : l.conclusion∈p)
    (rule : ContextStep ls l.context l.conclusion) : ∃t, Checked (premises p ls) (cutWeight p.length F) t (lemmaFormula p l) ∧ t.nodeCount≤lineBudget p.length := by
  let B := cutWeight p.length F
  let Δ := needed p l.context ++ premises p ls
  have high : formulaBudget p.length F≤B := by dsimp [B,cutWeight];omega
  suffices ∃t, Checked Δ B t l.conclusion ∧ t.nodeCount≤3+4*p.length by
    obtain ⟨t,checked,bound⟩ := this
    refine ⟨_,close_formula _ checked ((lemma_weight p l cap out).trans high),?_⟩
    rw [closeOver_nodeCount];have := List.length_filter_le (fun f => decide (f∈l.context)) p
    change t.nodeCount+(needed p l.context).length≤_
    unfold needed lineBudget;omega
  dsimp [Δ,B]
  obtain ⟨Γ,f,k⟩ := l
  simp only at rule ⊢
  cases rule with
  | @hyp a used =>
    have fit := (cap _ out).trans ((show F≤formulaBudget p.length F from Nat.le_add_right ..).trans high)
    exact ⟨_,Checked.hyp ⟨List.mem_append_left _ (needed_mem.mpr ⟨out,used⟩),fit⟩,by change 1≤3+4*p.length;omega⟩
  | @intro a b child member eq available =>
    
    let tail := needed p Γ++premises p ls
    have args : needed p child.context⊆a::tail := by
      intro f hf;obtain ⟨hf,used⟩ := needed_mem.mp hf
      rcases List.mem_cons.mp (available used) with rfl|next
      · exact List.mem_cons_self
      · exact List.mem_cons_of_mem _ (List.mem_append_left _ (needed_mem.mpr ⟨hf,next⟩))
    have prior := read_checked (Γ:=a::tail) cap member (members child member)
      (fun _ hm => List.mem_cons_of_mem _ (List.mem_append_right _ hm)) args
    rw [eq] at prior
    refine ⟨_,prior.intro ((cap _ out).trans ((show F≤formulaBudget p.length F from Nat.le_add_right ..).trans high)),?_⟩
    have := read_nodes p child
    change (readLine p child).nodeCount+1≤_;omega
  | @elim a b left right hm hn lm rm subs subr =>
    have get (v : Line) (hv : v∈ls) (sub : v.context⊆Γ) :=
      read_checked (Γ:=needed p Γ++premises p ls) cap hv (members v hv) (List.subset_append_right ..)
        (fun _ hf => List.mem_append_left _ (needed_mem.mpr ⟨(needed_mem.mp hf).1,sub (needed_mem.mp hf).2⟩))
    have major := get left hm subs
    have minor := get right hn subr
    rw [lm] at major
    rw [rm] at minor
    refine ⟨_,major.elim minor,?_⟩
    change (readLine p left).nodeCount+(readLine p right).nodeCount+1≤_
    have := read_nodes p left;have := read_nodes p right;omega


end DLDS.NonHamiltonicity.GraphProof.WitnessSize
