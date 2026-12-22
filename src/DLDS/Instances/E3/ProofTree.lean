import DLDS.NonHamiltonicity.ContextBridge

 

namespace DLDS.Instances.E3
def _root_.DLDS.Instances.E3.data0 : Formula := .atom "X1v3"
def _root_.DLDS.Instances.E3.data1 : Formula := .atom "q"
def _root_.DLDS.Instances.E3.data2 : Formula := .implication _root_.DLDS.Instances.E3.data0 _root_.DLDS.Instances.E3.data1
def _root_.DLDS.Instances.E3.data3 : Formula := .atom "X1v2"
def _root_.DLDS.Instances.E3.data4 : Formula := .implication _root_.DLDS.Instances.E3.data3 _root_.DLDS.Instances.E3.data1
def _root_.DLDS.Instances.E3.data5 : Formula := .atom "X1v1"
def _root_.DLDS.Instances.E3.data6 : Formula := .implication _root_.DLDS.Instances.E3.data5 _root_.DLDS.Instances.E3.data1
def _root_.DLDS.Instances.E3.data7 : Formula := .atom "ORX1"
def _root_.DLDS.Instances.E3.data8 : Formula := .implication _root_.DLDS.Instances.E3.data7 _root_.DLDS.Instances.E3.data1
def _root_.DLDS.Instances.E3.data9 : Formula := .implication _root_.DLDS.Instances.E3.data6 _root_.DLDS.Instances.E3.data8
def _root_.DLDS.Instances.E3.data10 : Formula := .implication _root_.DLDS.Instances.E3.data4 _root_.DLDS.Instances.E3.data9
def _root_.DLDS.Instances.E3.data11 : Formula := .implication _root_.DLDS.Instances.E3.data2 _root_.DLDS.Instances.E3.data10
def _root_.DLDS.Instances.E3.data12 : Formula := .atom "X2v3"
def _root_.DLDS.Instances.E3.data13 : Formula := .implication _root_.DLDS.Instances.E3.data12 _root_.DLDS.Instances.E3.data1
def _root_.DLDS.Instances.E3.data14 : Formula := .atom "X2v2"
def _root_.DLDS.Instances.E3.data15 : Formula := .implication _root_.DLDS.Instances.E3.data14 _root_.DLDS.Instances.E3.data1
def _root_.DLDS.Instances.E3.data16 : Formula := .atom "X2v1"
def _root_.DLDS.Instances.E3.data17 : Formula := .implication _root_.DLDS.Instances.E3.data16 _root_.DLDS.Instances.E3.data1
def _root_.DLDS.Instances.E3.data18 : Formula := .atom "ORX2"
def _root_.DLDS.Instances.E3.data19 : Formula := .implication _root_.DLDS.Instances.E3.data18 _root_.DLDS.Instances.E3.data1
def _root_.DLDS.Instances.E3.data20 : Formula := .implication _root_.DLDS.Instances.E3.data17 _root_.DLDS.Instances.E3.data19
def _root_.DLDS.Instances.E3.data21 : Formula := .implication _root_.DLDS.Instances.E3.data15 _root_.DLDS.Instances.E3.data20
def _root_.DLDS.Instances.E3.data22 : Formula := .implication _root_.DLDS.Instances.E3.data13 _root_.DLDS.Instances.E3.data21
def _root_.DLDS.Instances.E3.data23 : Formula := .implication _root_.DLDS.Instances.E3.data0 _root_.DLDS.Instances.E3.data13
def _root_.DLDS.Instances.E3.data24 : Formula := .implication _root_.DLDS.Instances.E3.data0 _root_.DLDS.Instances.E3.data15
def _root_.DLDS.Instances.E3.data25 : Formula := .implication _root_.DLDS.Instances.E3.data0 _root_.DLDS.Instances.E3.data17
def _root_.DLDS.Instances.E3.data26 : Formula := .implication _root_.DLDS.Instances.E3.data3 _root_.DLDS.Instances.E3.data13
def _root_.DLDS.Instances.E3.data27 : Formula := .implication _root_.DLDS.Instances.E3.data3 _root_.DLDS.Instances.E3.data15
def _root_.DLDS.Instances.E3.data28 : Formula := .implication _root_.DLDS.Instances.E3.data3 _root_.DLDS.Instances.E3.data17
def _root_.DLDS.Instances.E3.data29 : Formula := .implication _root_.DLDS.Instances.E3.data5 _root_.DLDS.Instances.E3.data13
def _root_.DLDS.Instances.E3.data30 : Formula := .implication _root_.DLDS.Instances.E3.data5 _root_.DLDS.Instances.E3.data15
def _root_.DLDS.Instances.E3.data31 : Formula := .implication _root_.DLDS.Instances.E3.data5 _root_.DLDS.Instances.E3.data17

def sourceData : DLDS.NonHamiltonicity.HamiltonianContext.Positional.SourceGraphData := { n := 3, vertices := [1, 2, 3], edges := [], undirected := true }
def context : List Formula := [_root_.DLDS.Instances.E3.data11, _root_.DLDS.Instances.E3.data22, _root_.DLDS.Instances.E3.data23, _root_.DLDS.Instances.E3.data24, _root_.DLDS.Instances.E3.data25, _root_.DLDS.Instances.E3.data18, _root_.DLDS.Instances.E3.data26, _root_.DLDS.Instances.E3.data27, _root_.DLDS.Instances.E3.data28, _root_.DLDS.Instances.E3.data29, _root_.DLDS.Instances.E3.data30, _root_.DLDS.Instances.E3.data31, _root_.DLDS.Instances.E3.data7]

end DLDS.Instances.E3
