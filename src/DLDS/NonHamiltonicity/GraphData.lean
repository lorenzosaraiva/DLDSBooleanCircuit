import DLDS.Flow.Grid.BranchingCompleteness
import DLDS.Flow.Grid.NaturalDeduction.GridDerivations

 

section

namespace DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness

structure PlainNode where
  id : Nat
  formula : Formula
  premises : List Nat
  deriving Repr, BEq

structure Imported where
  body : DLDS.NaturalDeduction.Tree
  originalIds : List Nat
  deriving Repr

def reconstruct : Nat → List PlainNode → Nat → Except String Imported
  | 0, _, _ => .error "cycle or exhausted node fuel"
  | fuel + 1, nodes, id => do
      let some owner := nodes.find? (fun node => node.id == id)
        | throw "missing premise or root ID"
      match owner.premises with
      | [] => return ⟨.hyp owner.formula, [id]⟩
      | [child] =>
          let premise ← reconstruct fuel nodes child
          match owner.formula with
          | .atom _ => throw "one-premise node is not implication introduction"
          | .implication alpha beta =>
              if premise.body.conclusion != beta then
                throw "introduction premise does not conclude the consequent"
              return ⟨.intro alpha beta premise.body, id :: premise.originalIds⟩
      | [left, right] =>
          let l ← reconstruct fuel nodes left
          let r ← reconstruct fuel nodes right
          let lf := l.body.conclusion
          let rf := r.body.conclusion
          let lc := match lf with
            | .implication alpha beta => alpha == rf && beta == owner.formula
            | _ => false
          let rc := match rf with
            | .implication alpha beta => alpha == lf && beta == owner.formula
            | _ => false
          if lc == rc then throw "elimination roles missing or ambiguous"
          if lc then
            return ⟨.elim rf owner.formula l.body r.body,
              id :: (l.originalIds ++ r.originalIds)⟩
          else
            return ⟨.elim lf owner.formula r.body l.body,
              id :: (r.originalIds ++ l.originalIds)⟩
      | _ => throw "more than two plain premises"

def importPlainTree (nodes : List PlainNode) : Except String Imported := do
  let ids := nodes.map PlainNode.id
  if ids.eraseDups.length != ids.length then throw "duplicate node ID"
  let usedAsPremise := nodes.flatMap PlainNode.premises
  let roots := ids.filter (fun id => !usedAsPremise.contains id)
  let [root] := roots | throw "not a unique root"
  let imported ← reconstruct (nodes.length + 1) nodes root
  if imported.originalIds.eraseDups.length != imported.originalIds.length then
    throw "shared or cyclic original occurrence"
  if imported.originalIds.length != nodes.length ||
      !ids.all imported.originalIds.contains then throw "disconnected or fabricated node"
  if imported.body.nodeCount != nodes.length then throw "node-count mismatch"
  if (nodes.map (fun node => node.premises.length)).foldl (· + ·) 0 + 1 != nodes.length then
    throw "plain tree edge-count mismatch"
  if imported.body.wellFormedB then return imported
  else throw "reconstructed body not well formed"

end DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding

end
section
open DLDS.Flow.Semantic

namespace DLDS.Compression.CompressionStructure

theorem cardinality_eraseDups {α : Type} [DecidableEq α] (xs : List α) :
    xs.toFinset.card = xs.eraseDups.length := by
  have equal : xs.toFinset = xs.eraseDups.toFinset := by ext x; simp
  rw [equal]
  exact List.toFinset_card_of_nodup (DLDS.Flow.Semantic.List.eraseDups_nodup' xs)


end DLDS.Compression.CompressionStructure

end
