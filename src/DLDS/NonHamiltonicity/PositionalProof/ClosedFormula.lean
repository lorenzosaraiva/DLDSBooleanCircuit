import DLDS.NonHamiltonicity.PositionalProof.VerifiedSearch

 

namespace DLDS.NonHamiltonicity
open DLDS.NonHamiltonicity.GraphProof
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness DLDS.NonHamiltonicity.HamiltonianContext.Positional DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
open PathGraph (schemaList)
variable (relation : Nat → Nat → Bool)

/-- A full fixed-order context with both orientations of each missing-edge formula. -/
def schemaContext (n : Nat) : List Formula :=
  let g := source relation n
  let ws := schemaList n
  let flipped := ws.filterMap fun w => match w with
    | .nonedge i u v false => some (DLDS.NonHamiltonicity.HamiltonianContext.Positional.SchemaWitness.nonedge i u v true)
    | _ => none
  ((ws++flipped).filter (fun w => decide (WitnessValid g w))).map (checkedFormula g)

theorem schema_contains (n : Nat) {f : Formula} (ok : Allowed relation n f) :
    f ∈ schemaContext relation n := by
  obtain ⟨w,hw,check⟩ := ok
  obtain ⟨eq,valid⟩ := Bool.and_eq_true_iff.mp check
  exact List.mem_map.mpr ⟨w,List.mem_filter.mpr ⟨List.mem_append_left _ hw,valid⟩,
    ((formulaEqB_iff ..).mp eq).symm⟩

theorem derivation_from_enclosing_context (t : DLDS.NaturalDeduction.Tree) (wf : t.wellFormedB=true)
    (context : List Formula) (contains : ∀ f∈t.dependencies, f∈context) :
    DLDS.NaturalDeduction.Derives [] (chain context t.conclusion) := by
  have closed : (closeOver context t).dependencies=[] := by
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro f h
    obtain ⟨dep,free⟩ := (mem_closeOver_dependencies context t f).mp h
    exact free (contains f dep)
  apply extracted_certificate_sound (closeOver_wellFormed context t wf) _ closed
  rw [closeOver_conclusion,curry_eq_chain]

theorem full_context_derivation (n : Nat) (enough : 3 ≤ n)
    (noCycle : ¬HasHamiltonianCycle (formalGraph (source relation n) (source_checked relation n enough))) :
    DLDS.NaturalDeduction.Derives [] (chain (schemaContext relation n) (q canonicalNames)) := by
  simpa only [body_conclusion,result] using derivation_from_enclosing_context (body (graphEdge relation n) n) (body_formed _ n (by omega))
    (schemaContext relation n) (fun f h => schema_contains relation n (body_context relation n enough noCycle f h))

end DLDS.NonHamiltonicity
