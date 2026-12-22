import Verso
import VersoManual
import VersoBlueprint
import DLDS.Compression.RuleCatalogue.Rules

open Verso.Genre Verso.Genre.Manual Informal
set_option maxRecDepth 32768

#doc (Manual) "The rules of compression" =>

%%%
number := false
%%%

:::theorem "d-b99b9d52484cc957" (lean := "DLDS.Compression.RuleCatalogue.catalogue_names")
Table 4.1

`DLDS.Compression.RuleCatalogue.catalogue_names`

```
DLDS.Compression.RuleCatalogue.catalogue_names : DLDS.Compression.RuleCatalogue.Rule.all.Nodup ∧
  List.map DLDS.Compression.RuleCatalogue.Rule.name DLDS.Compression.RuleCatalogue.Rule.all =
    have y :=
      have y :=
        have y := ["Re3XE", "Rv3XI", "Re3XI", "Re2XH", "Rv2XH"];
        "Rv2HH" :: "Re2HH" :: "Rv3XH" :: "Re3XH" :: "Rv3XE" :: y;
      have y := "Re2IH" :: "Rv2HI" :: "Re2HI" :: "Rv2HE" :: "Re2HE" :: y;
      "Re2II" :: "Rv2IE" :: "Re2IE" :: "Rv2IH" :: y;
    have y :=
      have y := "Rv2EE" :: "Re2EE" :: "Rv2EH" :: "Re2EH" :: "Rv2II" :: y;
      "R1XH" :: "R1XE" :: "R1XI" :: "Rv2EI" :: "Re2EI" :: y;
    have y := "R0IE" :: "R0II" :: "R0EH" :: "R0EI" :: "R0EE" :: y;
    "R0HH" :: "R0HI" :: "R0HE" :: "R0IH" :: y
```

Axioms: none.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/RuleCatalogue/Rules.lean#L184)
:::

:::theorem "d-07fa5ef13257f1d6" (lean := "DLDS.Compression.RuleCatalogue.unique_shapes")
Table 4.1

`DLDS.Compression.RuleCatalogue.unique_shapes`

```
DLDS.Compression.RuleCatalogue.unique_shapes : (List.map DLDS.Compression.RuleCatalogue.Rule.shape
    DLDS.Compression.RuleCatalogue.Rule.all).Nodup
```

Axioms: none.

[Lean source](https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/src/DLDS/Compression/RuleCatalogue/Rules.lean#L224)
:::
