import DLDS.Compression.CompactForm.Bits
import DLDS.Compression.CompactForm.Sharing
import DLDS.Compression.ContractionScan.Certificate
import DLDS.Compression.ContractionScan.Driver
import DLDS.Compression.ContractionScan.Geometry
import DLDS.Compression.ContractionScan.Independence
import DLDS.Compression.ContractionScan.Instances
import DLDS.Compression.ContractionScan.Separation
import DLDS.Compression.ContractionScan.Sharing
import DLDS.Compression.Export.PastErasureDomain
import DLDS.Compression.RuleCatalogue.Rules
import DLDS.Compression.SharingPaths.CompletedColours
import DLDS.Compression.TreeVertexBound
import DLDS.Flow.Certificate.ContextCertificate.TreeContexts
import DLDS.Flow.Certificate.CrossCertificate.FilterBounds
import DLDS.Flow.Certificate.MixedPositions
import DLDS.Flow.ColourClasses.CanonicalRewrite
import DLDS.Flow.Grid.BranchingCompleteness
import DLDS.Flow.Receiver.CombinedChecks.Views
import DLDS.Flow.Validity.GraphValidity
import DLDS.Flow.Validity.ProductionValidity.Completeness
import DLDS.Flow.Validity.ProductionValidity.Main
import DLDS.Flow.Validity.RootConsequences
import DLDS.Flow.Validity.TreeRows
import DLDS.Flow.ValidityResults
import DLDS.Graph.DLDS
import DLDS.Instances.FiveVertices.EdgeAndThreeIsolates
import DLDS.Instances.FiveVertices.EmptyFive
import DLDS.Instances.FiveVertices.FiveVertexPath
import DLDS.Instances.FiveVertices.MatchingAndIsolate
import DLDS.Instances.FiveVertices.PathAndTwoIsolates
import DLDS.NaturalDeduction.Ordinary.RootedSupport
import DLDS.NonHamiltonicity.CoveringProof.Clique
import DLDS.NonHamiltonicity.CoveringProof.Equivalence
import DLDS.NonHamiltonicity.CoveringProof.GraphCertificates
import DLDS.NonHamiltonicity.CoveringProof.ShortTrees
import DLDS.NonHamiltonicity.GraphFormula.Derivability
import DLDS.NonHamiltonicity.GraphFormula.Size
import DLDS.NonHamiltonicity.PositionalProof.Dimensions
import DLDS.NonHamiltonicity.PositionalProof.MissingClosure
import DLDS.NonHamiltonicity.PositionalProof.OrderWidth
import DLDS.NonHamiltonicity.RulesAlone.Acceptance
import DLDS.NonHamiltonicity.SchemaWitness.Counting
import DLDS.NonHamiltonicity.SchemaWitness.FullTreeBounds
import DLDS.NonHamiltonicity.SchemaWitness.GraphCertificates
import DLDS.ProofSearch.GridSearch.BinaryCircuit
import DLDS.ProofSearch.GridSearch.BinaryDensity
import DLDS.ProofSearch.GridSearch.BinaryResources
import DLDS.Search.BinarySelector
import DLDS.Search.Circuit.CombinedPrograms.Counts
import DLDS.Search.Circuit.CombinedPrograms.Oracle
import DLDS.Search.Circuit.CombinedPrograms.Polynomial
import DLDS.Search.LocalTests
import DLDS.Search.ReadingCellCost
import DLDS.Search.ReadingComponent
import DLDS.Search.ReadingSelectors
import DLDS.Search.ReadingTests
import DLDS.Search.RouteTests
import DLDS.Search.SelectorOracle
import DLDS.Search.StructuredCombinedOracle
import DLDS.Size.Bits.AssignmentEncoding
import DLDS.Size.Cost.CombinedRoutesComplete
import DLDS.Size.Graph.SymbolCount
import DLDS.Size.SharingFamily.PathMultiplicity

/-! The statements cited in the thesis, in its order, each with its axioms. -/


#check @DLDS.Flow.productions_authorized
#print axioms DLDS.Flow.productions_authorized
#check @DLDS.Flow.Domain
#print axioms DLDS.Flow.Domain
#check @DLDS.Flow.UnitLevels
#print axioms DLDS.Flow.UnitLevels
#check @DLDS.Flow.Valid
#print axioms DLDS.Flow.Valid
#check @DLDS.Flow.ValidWith
#print axioms DLDS.Flow.ValidWith
#check @DLDS.Flow.stored_eq_routes
#print axioms DLDS.Flow.stored_eq_routes
#check @DLDS.Flow.valid_iff_certificate
#print axioms DLDS.Flow.valid_iff_certificate
#check @DLDS.Flow.valid_iff_grid
#print axioms DLDS.Flow.valid_iff_grid
#check @DLDS.Flow.valid_iff_readings
#print axioms DLDS.Flow.valid_iff_readings
#check @DLDS.Flow.Readings.occurrence_iff
#print axioms DLDS.Flow.Readings.occurrence_iff
#check @DLDS.Flow.three_views
#print axioms DLDS.Flow.three_views
#check @DLDS.Flow.sound_of_some_productions
#print axioms DLDS.Flow.sound_of_some_productions
#check @DLDS.Flow.main
#print axioms DLDS.Flow.main
#check @DLDS.Flow.encoded_tree_valid
#print axioms DLDS.Flow.encoded_tree_valid
#check @DLDS.Compression.derivable_iff_valid
#print axioms DLDS.Compression.derivable_iff_valid
#check @DLDS.Compression.RuleCatalogue.catalogue_names
#print axioms DLDS.Compression.RuleCatalogue.catalogue_names
#check @DLDS.Compression.RuleCatalogue.unique_shapes
#print axioms DLDS.Compression.RuleCatalogue.unique_shapes
#check @DLDS.Compression.compress
#print axioms DLDS.Compression.compress
#check @DLDS.Compression.compress_valid
#print axioms DLDS.Compression.compress_valid
#check @DLDS.Compression.compress_eq_compressGraph
#print axioms DLDS.Compression.compress_eq_compressGraph
#check @DLDS.Compression.compress_nodes_le
#print axioms DLDS.Compression.compress_nodes_le
#check @DLDS.Instances.E3.compressed_valid
#print axioms DLDS.Instances.E3.compressed_valid
#check @DLDS.Instances.E3.no_hamiltonian_cycle
#print axioms DLDS.Instances.E3.no_hamiltonian_cycle
#check @DLDS.Instances.E4.compressed_valid
#print axioms DLDS.Instances.E4.compressed_valid
#check @DLDS.Instances.E4.no_hamiltonian_cycle
#print axioms DLDS.Instances.E4.no_hamiltonian_cycle
#check @DLDS.Instances.EdgeAndThreeIsolates.compressed_valid
#print axioms DLDS.Instances.EdgeAndThreeIsolates.compressed_valid
#check @DLDS.Instances.EdgeAndThreeIsolates.no_hamiltonian_cycle
#print axioms DLDS.Instances.EdgeAndThreeIsolates.no_hamiltonian_cycle
#check @DLDS.Instances.EmptyFive.compressed_valid
#print axioms DLDS.Instances.EmptyFive.compressed_valid
#check @DLDS.Instances.EmptyFive.no_hamiltonian_cycle
#print axioms DLDS.Instances.EmptyFive.no_hamiltonian_cycle
#check @DLDS.Instances.FiveVertexPath.compressed_valid
#print axioms DLDS.Instances.FiveVertexPath.compressed_valid
#check @DLDS.Instances.FiveVertexPath.no_hamiltonian_cycle
#print axioms DLDS.Instances.FiveVertexPath.no_hamiltonian_cycle
#check @DLDS.Instances.K2_2K1.compressed_valid
#print axioms DLDS.Instances.K2_2K1.compressed_valid
#check @DLDS.Instances.K2_2K1.no_hamiltonian_cycle
#print axioms DLDS.Instances.K2_2K1.no_hamiltonian_cycle
#check @DLDS.Instances.K2_K1.compressed_valid
#print axioms DLDS.Instances.K2_K1.compressed_valid
#check @DLDS.Instances.K2_K1.no_hamiltonian_cycle
#print axioms DLDS.Instances.K2_K1.no_hamiltonian_cycle
#check @DLDS.Instances.K3_K1.compressed_valid
#print axioms DLDS.Instances.K3_K1.compressed_valid
#check @DLDS.Instances.K3_K1.no_hamiltonian_cycle
#print axioms DLDS.Instances.K3_K1.no_hamiltonian_cycle
#check @DLDS.Instances.MatchingAndIsolate.compressed_valid
#print axioms DLDS.Instances.MatchingAndIsolate.compressed_valid
#check @DLDS.Instances.MatchingAndIsolate.no_hamiltonian_cycle
#print axioms DLDS.Instances.MatchingAndIsolate.no_hamiltonian_cycle
#check @DLDS.Instances.P3.compressed_valid
#print axioms DLDS.Instances.P3.compressed_valid
#check @DLDS.Instances.P3.no_hamiltonian_cycle
#print axioms DLDS.Instances.P3.no_hamiltonian_cycle
#check @DLDS.Instances.P3_K1.compressed_valid
#print axioms DLDS.Instances.P3_K1.compressed_valid
#check @DLDS.Instances.P3_K1.no_hamiltonian_cycle
#print axioms DLDS.Instances.P3_K1.no_hamiltonian_cycle
#check @DLDS.Instances.P4.compressed_valid
#print axioms DLDS.Instances.P4.compressed_valid
#check @DLDS.Instances.P4.no_hamiltonian_cycle
#print axioms DLDS.Instances.P4.no_hamiltonian_cycle
#check @DLDS.Instances.PathAndTwoIsolates.compressed_valid
#print axioms DLDS.Instances.PathAndTwoIsolates.compressed_valid
#check @DLDS.Instances.PathAndTwoIsolates.no_hamiltonian_cycle
#print axioms DLDS.Instances.PathAndTwoIsolates.no_hamiltonian_cycle
#check @DLDS.Instances.Paw.compressed_valid
#print axioms DLDS.Instances.Paw.compressed_valid
#check @DLDS.Instances.Paw.no_hamiltonian_cycle
#print axioms DLDS.Instances.Paw.no_hamiltonian_cycle
#check @DLDS.Instances.Star.compressed_valid
#print axioms DLDS.Instances.Star.compressed_valid
#check @DLDS.Instances.Star.no_hamiltonian_cycle
#print axioms DLDS.Instances.Star.no_hamiltonian_cycle
#check @DLDS.Instances.TwoK2.compressed_valid
#print axioms DLDS.Instances.TwoK2.compressed_valid
#check @DLDS.Instances.TwoK2.no_hamiltonian_cycle
#print axioms DLDS.Instances.TwoK2.no_hamiltonian_cycle
#check @DLDS.Flow.accepted_iff_no_failed_position
#print axioms DLDS.Flow.accepted_iff_no_failed_position
#check @DLDS.Flow.failed_check_rows
#print axioms DLDS.Flow.failed_check_rows
#check @DLDS.Flow.Circuit.program_correct
#print axioms DLDS.Flow.Circuit.program_correct
#check @DLDS.Flow.Circuit.oracle_xor
#print axioms DLDS.Flow.Circuit.oracle_xor
#check @DLDS.Flow.Circuit.polynomial_resources
#print axioms DLDS.Flow.Circuit.polynomial_resources
#check @DLDS.ProofSearch.derivable_iff_marked
#print axioms DLDS.ProofSearch.derivable_iff_marked
#check @DLDS.ProofSearch.LevelAssignments.readOrbit_card
#print axioms DLDS.ProofSearch.LevelAssignments.readOrbit_card
#check @DLDS.ProofSearch.marked_density
#print axioms DLDS.ProofSearch.marked_density
#check @DLDS.ProofSearch.oracle_xor
#print axioms DLDS.ProofSearch.oracle_xor
#check @DLDS.ProofSearch.polynomial_resources
#print axioms DLDS.ProofSearch.polynomial_resources
#check @DLDS.Search.LocalTests.accepted_combined
#print axioms DLDS.Search.LocalTests.accepted_combined
#check @DLDS.Search.LocalTests.rejected_density
#print axioms DLDS.Search.LocalTests.rejected_density
#check @DLDS.Search.BinarySelector.rejected_binary_density
#print axioms DLDS.Search.BinarySelector.rejected_binary_density
#check @DLDS.Search.LocalTests.elim_bits
#print axioms DLDS.Search.LocalTests.elim_bits
#check @DLDS.Search.RouteTests.valid_iff_route_tests
#print axioms DLDS.Search.RouteTests.valid_iff_route_tests
#check @DLDS.Search.RouteTests.produced_congr
#print axioms DLDS.Search.RouteTests.produced_congr
#check @DLDS.Search.ReadingTests.valid_all_pass
#print axioms DLDS.Search.ReadingTests.valid_all_pass
#check @DLDS.Search.ReadingTests.invalid_density
#print axioms DLDS.Search.ReadingTests.invalid_density
#check @DLDS.Search.ReadingTests.root_fails_iff_readings
#print axioms DLDS.Search.ReadingTests.root_fails_iff_readings
#check @DLDS.Search.ReadingSelectors.run_iff_yields
#print axioms DLDS.Search.ReadingSelectors.run_iff_yields
#check @DLDS.Search.SelectorRegister.valid_register_clear
#print axioms DLDS.Search.SelectorRegister.valid_register_clear
#check @DLDS.Search.SelectorRegister.invalid_iff_marked
#print axioms DLDS.Search.SelectorRegister.invalid_iff_marked
#check @DLDS.Search.ReadingOracle.reading_component_correct
#print axioms DLDS.Search.ReadingOracle.reading_component_correct
#check @DLDS.Search.ReadingOracle.reading_cell_bound
#print axioms DLDS.Search.ReadingOracle.reading_cell_bound
#check @DLDS.Search.ReadingOracle.allowance_le_slot_polynomial
#print axioms DLDS.Search.ReadingOracle.allowance_le_slot_polynomial
#check @DLDS.Search.ReadingOracle.combined_xor
#print axioms DLDS.Search.ReadingOracle.combined_xor
#check @DLDS.Search.ReadingOracle.structured_valid_identity
#print axioms DLDS.Search.ReadingOracle.structured_valid_identity
#check @DLDS.Flow.Circuit.gateCount_eq
#print axioms DLDS.Flow.Circuit.gateCount_eq
#check @DLDS.Flow.Circuit.wireCount_eq
#print axioms DLDS.Flow.Circuit.wireCount_eq
#check @DLDS.Flow.Costed.checker_bound
#print axioms DLDS.Flow.Costed.checker_bound
#check @DLDS.Size.graphSize
#print axioms DLDS.Size.graphSize
#check @DLDS.Size.routeCount
#print axioms DLDS.Size.routeCount
#check @DLDS.Compression.compress_vertex_bound_of_tree
#print axioms DLDS.Compression.compress_vertex_bound_of_tree
#check @DLDS.Size.contextWidth
#print axioms DLDS.Size.contextWidth
#check @DLDS.Compression.compress_edge_context
#print axioms DLDS.Compression.compress_edge_context
#check @DLDS.Compression.compress_labels_bound
#print axioms DLDS.Compression.compress_labels_bound
#check @DLDS.Size.rewriteColours
#print axioms DLDS.Size.rewriteColours
#check @DLDS.Compression.compress_rewritten_size
#print axioms DLDS.Compression.compress_rewritten_size
#check @DLDS.Size.SharingFamily.compressed_path_multiplicity
#print axioms DLDS.Size.SharingFamily.compressed_path_multiplicity
#check @DLDS.Size.SharingFamily.tree
#print axioms DLDS.Size.SharingFamily.tree
#check @DLDS.Size.SharingFamily.compressed_exact_routes
#print axioms DLDS.Size.SharingFamily.compressed_exact_routes
#check @DLDS.Size.SharingFamily.compressed_size_bounds
#print axioms DLDS.Size.SharingFamily.compressed_size_bounds
#check @DLDS.Size.SharingFamily.compressed_bit_polynomial
#print axioms DLDS.Size.SharingFamily.compressed_bit_polynomial
#check @DLDS.Size.SharingFamily.compressed_output
#print axioms DLDS.Size.SharingFamily.compressed_output
#check @DLDS.Size.SharingFamily.completed_sparse_words
#print axioms DLDS.Size.SharingFamily.completed_sparse_words
#check @DLDS.Compression.compress_compact_bit_bound
#print axioms DLDS.Compression.compress_compact_bit_bound
#check @DLDS.Compression.compress_compact_checker_bound
#print axioms DLDS.Compression.compress_compact_checker_bound
#check @DLDS.Size.DagProof.of_package
#print axioms DLDS.Size.DagProof.of_package
#check @DLDS.Size.DagProof.route_lower_bound
#print axioms DLDS.Size.DagProof.route_lower_bound
#check @DLDS.Compression.compress_rooted_deduction
#print axioms DLDS.Compression.compress_rooted_deduction
#check @DLDS.NonHamiltonicity.path_order_width
#print axioms DLDS.NonHamiltonicity.path_order_width
#check @DLDS.NonHamiltonicity.schemaFormula
#print axioms DLDS.NonHamiltonicity.schemaFormula
#check @DLDS.NonHamiltonicity.schema_formula_nodes
#print axioms DLDS.NonHamiltonicity.schema_formula_nodes
#check @DLDS.NonHamiltonicity.generated_proof_iff
#print axioms DLDS.NonHamiltonicity.generated_proof_iff
#check @DLDS.NonHamiltonicity.dimensions
#print axioms DLDS.NonHamiltonicity.dimensions
#check @DLDS.NonHamiltonicity.schema_derivable_iff
#print axioms DLDS.NonHamiltonicity.schema_derivable_iff
#check @DLDS.NonHamiltonicity.valid_root
#print axioms DLDS.NonHamiltonicity.valid_root
#check @DLDS.NonHamiltonicity.no_cycle_iff_checks
#print axioms DLDS.NonHamiltonicity.no_cycle_iff_checks
#check @DLDS.NonHamiltonicity.schema_tree_flow_witness
#print axioms DLDS.NonHamiltonicity.schema_tree_flow_witness
#check @DLDS.NonHamiltonicity.schema_order_nodes
#print axioms DLDS.NonHamiltonicity.schema_order_nodes
#check @DLDS.NonHamiltonicity.schema_node_upper
#print axioms DLDS.NonHamiltonicity.schema_node_upper
#check @DLDS.NonHamiltonicity.schema_clique_factorial_nodes
#print axioms DLDS.NonHamiltonicity.schema_clique_factorial_nodes
#check @DLDS.NonHamiltonicity.schema_empty_nodes
#print axioms DLDS.NonHamiltonicity.schema_empty_nodes
#check @DLDS.NonHamiltonicity.schema_path_nodes
#print axioms DLDS.NonHamiltonicity.schema_path_nodes
#check @DLDS.NonHamiltonicity.schema_empty_certificate
#print axioms DLDS.NonHamiltonicity.schema_empty_certificate
#check @DLDS.NonHamiltonicity.schema_path_certificate
#print axioms DLDS.NonHamiltonicity.schema_path_certificate
#check @DLDS.NonHamiltonicity.Covering.derivable_iff
#print axioms DLDS.NonHamiltonicity.Covering.derivable_iff
#check @DLDS.NonHamiltonicity.Covering.valid_root
#print axioms DLDS.NonHamiltonicity.Covering.valid_root
#check @DLDS.NonHamiltonicity.Covering.isolated_proof
#print axioms DLDS.NonHamiltonicity.Covering.isolated_proof
#check @DLDS.NonHamiltonicity.Covering.leaf_proof
#print axioms DLDS.NonHamiltonicity.Covering.leaf_proof
#check @DLDS.NonHamiltonicity.Covering.isolated_certificate
#print axioms DLDS.NonHamiltonicity.Covering.isolated_certificate
#check @DLDS.NonHamiltonicity.Covering.leaf_certificate
#print axioms DLDS.NonHamiltonicity.Covering.leaf_certificate
#check @DLDS.NonHamiltonicity.Covering.clique_witness_gap
#print axioms DLDS.NonHamiltonicity.Covering.clique_witness_gap
#check @DLDS.Flow.main_with
#print axioms DLDS.Flow.main_with
#check @DLDS.Compression.compress_eq_compressRules_of_accepted
#print axioms DLDS.Compression.compress_eq_compressRules_of_accepted
#check @DLDS.Size.SharingFamily.compress_eq_compressRules
#print axioms DLDS.Size.SharingFamily.compress_eq_compressRules
#check @DLDS.NonHamiltonicity.rules_accepted
#print axioms DLDS.NonHamiltonicity.rules_accepted
#check @DLDS.NonHamiltonicity.schema_rules_accepted
#print axioms DLDS.NonHamiltonicity.schema_rules_accepted
#check @DLDS.NonHamiltonicity.Covering.rules_accepted
#print axioms DLDS.NonHamiltonicity.Covering.rules_accepted
#check @DLDS.NonHamiltonicity.compress_eq_compressRules
#print axioms DLDS.NonHamiltonicity.compress_eq_compressRules
#check @DLDS.Search.LocalTests.accepted_iff_all_tests
#print axioms DLDS.Search.LocalTests.accepted_iff_all_tests
#check @DLDS.Search.LocalTests.valid_iff_tests
#print axioms DLDS.Search.LocalTests.valid_iff_tests
#check @DLDS.Search.LocalTests.intro_bits
#print axioms DLDS.Search.LocalTests.intro_bits
#check @DLDS.Search.LocalTests.passing_row_bits
#print axioms DLDS.Search.LocalTests.passing_row_bits
#check @DLDS.Search.LocalTests.bit_mismatch_fails
#print axioms DLDS.Search.LocalTests.bit_mismatch_fails
#check @DLDS.Search.LocalTests.single_elim_three_bits
#print axioms DLDS.Search.LocalTests.single_elim_three_bits
#check @DLDS.Search.RouteTests.route_tests_iff
#print axioms DLDS.Search.RouteTests.route_tests_iff
#check @DLDS.Search.RouteTests.sourceTest_elim_iff
#print axioms DLDS.Search.RouteTests.sourceTest_elim_iff
#check @DLDS.Search.RouteTests.route_tests_density
#print axioms DLDS.Search.RouteTests.route_tests_density
#check @DLDS.Search.SelectorOracle.oracle_xor_selector
#print axioms DLDS.Search.SelectorOracle.oracle_xor_selector
#check @DLDS.Search.SelectorOracle.accepted_no_marked
#print axioms DLDS.Search.SelectorOracle.accepted_no_marked
#check @DLDS.Search.SelectorOracle.rejected_marked_density
#print axioms DLDS.Search.SelectorOracle.rejected_marked_density
#check @DLDS.Compression.compress_vertex_bound
#print axioms DLDS.Compression.compress_vertex_bound
#check @DLDS.NonHamiltonicity.schema_context_length
#print axioms DLDS.NonHamiltonicity.schema_context_length
