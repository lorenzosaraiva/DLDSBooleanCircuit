import DLDS.Instances.E3.ProofTree

 

namespace DLDS.Instances.E4
def _root_.DLDS.Instances.E4.data0 : Formula := .atom "X1v4"

def _root_.DLDS.Instances.E4.data2 : Formula := .implication _root_.DLDS.Instances.E4.data0 _root_.DLDS.Instances.E3.data1


def _root_.DLDS.Instances.E4.data14 : Formula := .implication _root_.DLDS.Instances.E4.data2 _root_.DLDS.Instances.E3.data11
def _root_.DLDS.Instances.E4.data15 : Formula := .atom "X2v4"
def _root_.DLDS.Instances.E4.data16 : Formula := .implication _root_.DLDS.Instances.E4.data15 _root_.DLDS.Instances.E3.data1


def _root_.DLDS.Instances.E4.data28 : Formula := .implication _root_.DLDS.Instances.E4.data16 _root_.DLDS.Instances.E3.data22
def _root_.DLDS.Instances.E4.data29 : Formula := .implication _root_.DLDS.Instances.E4.data0 _root_.DLDS.Instances.E4.data16
def _root_.DLDS.Instances.E4.data30 : Formula := .implication _root_.DLDS.Instances.E4.data0 _root_.DLDS.Instances.E3.data13
def _root_.DLDS.Instances.E4.data31 : Formula := .implication _root_.DLDS.Instances.E4.data0 _root_.DLDS.Instances.E3.data15
def _root_.DLDS.Instances.E4.data32 : Formula := .implication _root_.DLDS.Instances.E4.data0 _root_.DLDS.Instances.E3.data17
def _root_.DLDS.Instances.E4.data33 : Formula := .implication _root_.DLDS.Instances.E3.data0 _root_.DLDS.Instances.E4.data16


def _root_.DLDS.Instances.E4.data37 : Formula := .implication _root_.DLDS.Instances.E3.data3 _root_.DLDS.Instances.E4.data16


def _root_.DLDS.Instances.E4.data41 : Formula := .implication _root_.DLDS.Instances.E3.data5 _root_.DLDS.Instances.E4.data16


def sourceData : DLDS.NonHamiltonicity.HamiltonianContext.Positional.SourceGraphData := { n := 4, vertices := [1, 2, 3, 4], edges := [], undirected := true }
def context : List Formula := [_root_.DLDS.Instances.E4.data14, _root_.DLDS.Instances.E4.data28, _root_.DLDS.Instances.E4.data29, _root_.DLDS.Instances.E4.data30, _root_.DLDS.Instances.E4.data31, _root_.DLDS.Instances.E4.data32, _root_.DLDS.Instances.E3.data18, _root_.DLDS.Instances.E4.data33, _root_.DLDS.Instances.E3.data23, _root_.DLDS.Instances.E3.data24, _root_.DLDS.Instances.E3.data25, _root_.DLDS.Instances.E4.data37, _root_.DLDS.Instances.E3.data26, _root_.DLDS.Instances.E3.data27, _root_.DLDS.Instances.E3.data28, _root_.DLDS.Instances.E4.data41, _root_.DLDS.Instances.E3.data29, _root_.DLDS.Instances.E3.data30, _root_.DLDS.Instances.E3.data31, _root_.DLDS.Instances.E3.data7]

end DLDS.Instances.E4
