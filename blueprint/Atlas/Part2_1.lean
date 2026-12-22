import Verso
import VersoManual
import VersoBlueprint
import DLDS.ProofSearch.GridSearch.BinaryCircuit
import DLDS.ProofSearch.GridSearch.BinaryDensity
import DLDS.ProofSearch.GridSearch.BinaryResources
import DLDS.Search.Circuit.CombinedPrograms.Counts
import DLDS.Search.LocalTests
import DLDS.Search.RouteTests

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "Verification and proof search · 2" =>

:::theorem "d-9a1168cfe7dde884" (lean := "DLDS.Search.LocalTests.bit_mismatch_fails")
Section 5.5, dependency bits Readings and positions

`DLDS.Search.LocalTests.bit_mismatch_fails`

```
DLDS.Search.LocalTests.bit_mismatch_fails : ∀ (productionList : DLDS.Flow.ProductionList) (c : DLDS.Flow.Certificate)
  (v : Vertex),
  (∃ r ∈ c.row v,
      ¬∃ entry ∈ productionList,
          (entry.1 == v) = true ∧
            DLDS.Flow.ProductionRows.authorizedB c.graph v entry.2 = true ∧
              DLDS.Search.LocalTests.ruleBits c v r entry.2) →
    ∀ (d : Graph) (slot : ℕ),
      DLDS.Flow.Positions.FailedAt (DLDS.Flow.ProductionRows.kernel productionList) d c
        (DLDS.Flow.Position.productionRow slot v)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/LocalTests.lean#L195)
:::

:::theorem "d-f678136029ad71c0" (lean := "DLDS.Search.LocalTests.single_elim_three_bits")
Section 5.5, dependency bits Readings and positions

`DLDS.Search.LocalTests.single_elim_three_bits`

```
DLDS.Search.LocalTests.single_elim_three_bits : ∀ (productionList : DLDS.Flow.ProductionList)
  (c : DLDS.Flow.Certificate) (v : Vertex) (major minor : DLDS.Flow.ProductionFlow.Use Vertex)
  (seeds : List (DLDS.Flow.ProductionFlow.Seed Vertex)) (rM rm : DLDS.Flow.Routes.Route),
  List.filter (fun e => e.1 == v) productionList = [(v, DLDS.Flow.ProductionFlow.Rule.elim major minor seeds)] →
    c.row major.port = [rM] →
      c.row minor.port = [rm] →
        c.row v = DLDS.Flow.Certificate.expectedRow (DLDS.Flow.ProductionRows.kernel productionList) c v →
          ∀ r ∈ c.row v,
            ∀ (H : Formula),
              DLDS.Search.LocalTests.depBit H r.1 =
                (DLDS.Search.LocalTests.depBit H rm.1 || DLDS.Search.LocalTests.depBit H rM.1)
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/LocalTests.lean#L210)
:::

:::theorem "d-dcfd62a3a89b92f3" (lean := "DLDS.Search.RouteTests.route_tests_iff")
Section 5.5, route tests Readings and positions

`DLDS.Search.RouteTests.route_tests_iff`

```
DLDS.Search.RouteTests.route_tests_iff : ∀ (d : Graph) (productionList : DLDS.Flow.ProductionList)
  (c : DLDS.Flow.Certificate),
  (∃ source target, ∀ t ∈ DLDS.Search.RouteTests.routeTests d productionList c source target, t = true) ↔
    DLDS.Flow.Certificate.Formed d c ∧
      DLDS.Flow.wellFormedB d = true ∧
        (∀ v ∈ d.NODES,
            ¬DLDS.Flow.ProductionValidity.ExtraProductionRoute productionList c v ∧
              ¬DLDS.Flow.ProductionValidity.MissingProductionRoute productionList c v) ∧
          DLDS.Flow.Certificate.RootsClosed d c
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/RouteTests.lean#L340)
:::

:::theorem "d-fda3a0e5314ace0a" (lean := "DLDS.Search.RouteTests.sourceTest_elim_iff")
Section 5.5, route tests Readings and positions

`DLDS.Search.RouteTests.sourceTest_elim_iff`

```
DLDS.Search.RouteTests.sourceTest_elim_iff : ∀ (productionList : DLDS.Flow.ProductionList) (c : DLDS.Flow.Certificate)
  (source : Vertex → ℕ → DLDS.Search.RouteTests.Origin) (v : Vertex) (a : ℕ) (r : DLDS.Flow.Routes.Route)
  (u z : DLDS.Flow.ProductionFlow.Use Vertex) (seeds : List (DLDS.Flow.ProductionFlow.Seed Vertex)),
  (c.row v)[a]? = some r →
    productionList[(source v a).entry]? = some (v, DLDS.Flow.ProductionFlow.Rule.elim u z seeds) →
      (DLDS.Search.RouteTests.sourceTest productionList c source v a = true ↔
        DLDS.Flow.ProductionRows.authorizedB c.graph v (DLDS.Flow.ProductionFlow.Rule.elim u z seeds) = true ∧
          ∃ x y t,
            (c.row u.port)[(source v a).major]? = some x ∧
              (c.row z.port)[(source v a).minor]? = some y ∧
                DLDS.Flow.ProductionFlow.cross u x = some t ∧
                  DLDS.Flow.ProductionFlow.cross z y = some t ∧
                    (DLDS.Flow.ProductionFlow.continuations (u.colour == 0 && z.colour == 0) t
                            seeds)[(source v a).word]? =
                        some r.2 ∧
                      DLDS.Flow.Routes.CanonicalDep r.1 ∧
                        ∀ (H : Formula),
                          DLDS.Search.LocalTests.depBit H r.1 =
                            (DLDS.Search.LocalTests.depBit H y.1 || DLDS.Search.LocalTests.depBit H x.1))
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/RouteTests.lean#L280)
:::

:::theorem "d-5d6af0955bfc2000" (lean := "DLDS.Search.RouteTests.route_tests_density")
Section 5.5, route tests Readings and positions

`DLDS.Search.RouteTests.route_tests_density`

```
 @DLDS.Search.RouteTests.route_tests_density : ∀ {X : Type u_1} [inst : Fintype X] (C : X → Bool) (d : Graph)
  (productionList : DLDS.Flow.ProductionList) (c : DLDS.Flow.Certificate)
  (source : Vertex → ℕ → DLDS.Search.RouteTests.Origin) (target : Vertex → DLDS.Search.RouteTests.Origin → ℕ),
  (∃ t ∈ DLDS.Search.RouteTests.routeTests d productionList c source target, t = false) →
    have tests := DLDS.Search.RouteTests.routeTests d productionList c source target;
    Fintype.card (X × Fin tests.length) ≤ tests.length * Fintype.card { p // (C p.1 && tests.get p.2) = false }
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/RouteTests.lean#L420)
:::

:::theorem "d-9c18ddabcd864933" (lean := "DLDS.ProofSearch.marked_density")
Theorem 5.6 Density of marked values

`DLDS.ProofSearch.marked_density`

```
DLDS.ProofSearch.marked_density : ∀ (goal : Formula),
  DLDS.NaturalDeduction.Derives [] goal →
    ∃ tree,
      tree.wellFormedB = true ∧
        tree.conclusion = goal ∧
          tree.dependencies = [] ∧
            ∀ (h : ℕ),
              tree.nodeCount ≤ h →
                2 ^
                    (DLDS.ProofSearch.GridSearch.binaryRowWidth tree.formulas.length
                        (tree.formulas.length + tree.nodeCount) *
                      (h - tree.nodeCount)) ≤
                  Fintype.card
                    (DLDS.ProofSearch.GridSearch.BinaryFlippingRegisters tree.formulas goal h
                      (tree.formulas.length + tree.nodeCount))
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/ProofSearch/GridSearch/BinaryDensity.lean#L109)
:::

:::theorem "d-c10bc72c0bb4f134" (lean := "DLDS.Flow.Circuit.gateCount_eq")
Section 5.6 Measured resources

`DLDS.Flow.Circuit.gateCount_eq`

```
 @DLDS.Flow.Circuit.gateCount_eq : ∀ {F : ℕ} (l : DLDS.Search.Circuit.Permitted.Layout F) (g : Graph)
  (tb : DLDS.Flow.ProductionRows.ProductionEntries),
  DLDS.Flow.Circuit.gateCount l g tb = List.length (DLDS.Flow.Circuit.program l g tb).oracle
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/Circuit/CombinedPrograms/Counts.lean#L46)
:::

:::theorem "d-a91ed4a623a118c1" (lean := "DLDS.Flow.Circuit.wireCount_eq")
Section 5.6 Measured resources

`DLDS.Flow.Circuit.wireCount_eq`

```
 @DLDS.Flow.Circuit.wireCount_eq : ∀ {F : ℕ} (l : DLDS.Search.Circuit.Permitted.Layout F) (g : Graph)
  (tb : DLDS.Flow.ProductionRows.ProductionEntries),
  DLDS.Flow.Circuit.wireCount l g tb = (DLDS.Flow.Circuit.program l g tb).wires
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/Circuit/CombinedPrograms/Counts.lean#L52)
:::

:::theorem "d-c9b230c0d0f2b2d1" (lean := "DLDS.ProofSearch.oracle_xor")
Theorem 5.7 The proof-search oracle

`DLDS.ProofSearch.oracle_xor`

```
DLDS.ProofSearch.oracle_xor : ∀ (fs : List Formula) (goal : Formula) (h K : ℕ)
  (register : DLDS.ProofSearch.GridSearch.BinaryRegister fs.length h K) (target : Bool),
  DLDS.Search.Circuit.eval (DLDS.ProofSearch.GridSearch.binaryPrefixCircuit fs goal h K)
      (DLDS.ProofSearch.GridSearch.binaryRegisterState fs goal h K register target) =
    DLDS.ProofSearch.GridSearch.binaryRegisterState fs goal h K register
      (target ^^
        DLDS.ProofSearch.GridSearch.prefixMarkedB fs goal h K (DLDS.ProofSearch.GridSearch.binaryDecode register))
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/ProofSearch/GridSearch/BinaryCircuit.lean#L59)
:::

:::theorem "d-9b9eb7f6b4fbbb11" (lean := "DLDS.ProofSearch.polynomial_resources")
Theorem 5.7 The proof-search oracle

`DLDS.ProofSearch.polynomial_resources`

```
DLDS.ProofSearch.polynomial_resources : ∀ (fs : List Formula) (goal : Formula) (h K : ℕ),
  List.length (DLDS.ProofSearch.GridSearch.binaryPrefixCircuit fs goal h K) ≤
      4 * DLDS.ProofSearch.GridSearch.binaryResourcePolynomial fs.length h K + 1 ∧
    (DLDS.ProofSearch.GridSearch.binaryPrefixProgram fs goal h K).wires ≤
      h * (3 + 3 * K + 2 * fs.length) + DLDS.ProofSearch.GridSearch.binaryResourcePolynomial fs.length h K + 1
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/ProofSearch/GridSearch/BinaryResources.lean#L59)
:::

:::theorem "d-8d7b4e619345693d" (lean := "DLDS.Search.LocalTests.accepted_combined")
Proposition 5.8 Failures of the combined test

`DLDS.Search.LocalTests.accepted_combined`

```
 @DLDS.Search.LocalTests.accepted_combined : ∀ {X : Type u_1} (C : X → Bool) (k : DLDS.Flow.Kernel) (d : Graph)
  (c : DLDS.Flow.Certificate),
  DLDS.Flow.Certificate.Accepted k d c →
    ∀
      (p :
        X × Fin (DLDS.Search.LocalTests.localPositions d).length × Fin (DLDS.Search.LocalTests.rootPositions d).length),
      DLDS.Search.LocalTests.combinedTest C (DLDS.Search.LocalTests.localTest k d c)
          (DLDS.Search.LocalTests.rootTest k d c) p =
        C p.1
```

Axioms: `propext`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/LocalTests.lean#L105)
:::

:::theorem "d-edc8aba633126678" (lean := "DLDS.Search.LocalTests.rejected_density")
Proposition 5.8 Failures of the combined test

`DLDS.Search.LocalTests.rejected_density`

```
 @DLDS.Search.LocalTests.rejected_density : ∀ {X : Type u_1} [inst : Fintype X] (C : X → Bool) (k : DLDS.Flow.Kernel)
  (d : Graph) (c : DLDS.Flow.Certificate),
  ¬DLDS.Flow.Certificate.Accepted k d c →
    Fintype.card
        (X ×
          Fin (DLDS.Search.LocalTests.localPositions d).length × Fin (DLDS.Search.LocalTests.rootPositions d).length) ≤
      (DLDS.Flow.Positions.positions d).length *
        Fintype.card
          { p //
            DLDS.Search.LocalTests.combinedTest C (DLDS.Search.LocalTests.localTest k d c)
                (DLDS.Search.LocalTests.rootTest k d c) p =
              false }
```

Axioms: `propext`, `Classical.choice`, `Quot.sound`.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Search/LocalTests.lean#L85)
:::
