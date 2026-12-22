import Measurements.CompleteAddresses

 

namespace Measurements.AddressObservations
open Lean DLDS.Compression DLDS.Compression.Fusion DLDS.Compression.SharingFamily DLDS.Flow
open Measurements.GraphCompression Measurements.CompleteAddresses
open Measurements.EndpointData DLDS.Flow.ProductionRows

def metrics (g : Graph) : Json :=
  let productionList := productions g
  let rows := ContractionScan.checkedRows (ProductionRows.kernel productionList) g
  Json.arr #[toJson g.NODES.length,toJson g.EDGES.length,toJson g.PATHS.length,toJson productionList.length,
    toJson ((rows.map (·.2.length)).sum),toJson (rows.foldl (fun n r => max n r.2.length) 0),toJson (validB g)]

end Measurements.AddressObservations
