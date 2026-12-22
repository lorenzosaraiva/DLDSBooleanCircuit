import DLDS.Instances.E4.ProofTree

 

namespace DLDS.Instances.K2_2K1


def _root_.DLDS.Instances.K2_2K1.data40 : Formula := .atom "X3v4"
def _root_.DLDS.Instances.K2_2K1.data41 : Formula := .implication _root_.DLDS.Instances.K2_2K1.data40 _root_.DLDS.Instances.E3.data1
def _root_.DLDS.Instances.K2_2K1.data42 : Formula := .atom "X3v3"
def _root_.DLDS.Instances.K2_2K1.data43 : Formula := .implication _root_.DLDS.Instances.K2_2K1.data42 _root_.DLDS.Instances.E3.data1
def _root_.DLDS.Instances.K2_2K1.data44 : Formula := .atom "X3v2"
def _root_.DLDS.Instances.K2_2K1.data45 : Formula := .implication _root_.DLDS.Instances.K2_2K1.data44 _root_.DLDS.Instances.E3.data1
def _root_.DLDS.Instances.K2_2K1.data46 : Formula := .atom "X3v1"
def _root_.DLDS.Instances.K2_2K1.data47 : Formula := .implication _root_.DLDS.Instances.K2_2K1.data46 _root_.DLDS.Instances.E3.data1
def _root_.DLDS.Instances.K2_2K1.data48 : Formula := .atom "ORX3"
def _root_.DLDS.Instances.K2_2K1.data49 : Formula := .implication _root_.DLDS.Instances.K2_2K1.data48 _root_.DLDS.Instances.E3.data1
def _root_.DLDS.Instances.K2_2K1.data50 : Formula := .implication _root_.DLDS.Instances.K2_2K1.data47 _root_.DLDS.Instances.K2_2K1.data49
def _root_.DLDS.Instances.K2_2K1.data51 : Formula := .implication _root_.DLDS.Instances.K2_2K1.data45 _root_.DLDS.Instances.K2_2K1.data50
def _root_.DLDS.Instances.K2_2K1.data52 : Formula := .implication _root_.DLDS.Instances.K2_2K1.data43 _root_.DLDS.Instances.K2_2K1.data51
def _root_.DLDS.Instances.K2_2K1.data53 : Formula := .implication _root_.DLDS.Instances.K2_2K1.data41 _root_.DLDS.Instances.K2_2K1.data52
def _root_.DLDS.Instances.K2_2K1.data54 : Formula := .implication _root_.DLDS.Instances.E3.data16 _root_.DLDS.Instances.K2_2K1.data41
def _root_.DLDS.Instances.K2_2K1.data55 : Formula := .implication _root_.DLDS.Instances.E3.data16 _root_.DLDS.Instances.K2_2K1.data43
def _root_.DLDS.Instances.K2_2K1.data56 : Formula := .implication _root_.DLDS.Instances.E3.data3 _root_.DLDS.Instances.K2_2K1.data45
def _root_.DLDS.Instances.K2_2K1.data57 : Formula := .implication _root_.DLDS.Instances.E3.data16 _root_.DLDS.Instances.K2_2K1.data47


def _root_.DLDS.Instances.K2_2K1.data60 : Formula := .implication _root_.DLDS.Instances.E3.data14 _root_.DLDS.Instances.K2_2K1.data41
def _root_.DLDS.Instances.K2_2K1.data61 : Formula := .implication _root_.DLDS.Instances.E3.data14 _root_.DLDS.Instances.K2_2K1.data43
def _root_.DLDS.Instances.K2_2K1.data62 : Formula := .implication _root_.DLDS.Instances.E3.data14 _root_.DLDS.Instances.K2_2K1.data45
def _root_.DLDS.Instances.K2_2K1.data63 : Formula := .implication _root_.DLDS.Instances.E3.data5 _root_.DLDS.Instances.K2_2K1.data47


def sourceData : DLDS.NonHamiltonicity.HamiltonianContext.Positional.SourceGraphData := { n := 4, vertices := [1, 2, 3, 4], edges := [(1, 2)], undirected := true }
def context : List Formula := [_root_.DLDS.Instances.E4.data14, _root_.DLDS.Instances.E4.data28, _root_.DLDS.Instances.E4.data29, _root_.DLDS.Instances.E4.data30, _root_.DLDS.Instances.E4.data31, _root_.DLDS.Instances.E4.data32, _root_.DLDS.Instances.E3.data18, _root_.DLDS.Instances.E4.data33, _root_.DLDS.Instances.E3.data23, _root_.DLDS.Instances.E3.data24, _root_.DLDS.Instances.E3.data25, _root_.DLDS.Instances.E4.data37, _root_.DLDS.Instances.E3.data26, _root_.DLDS.Instances.E3.data27, _root_.DLDS.Instances.K2_2K1.data53, _root_.DLDS.Instances.K2_2K1.data54, _root_.DLDS.Instances.K2_2K1.data55, _root_.DLDS.Instances.K2_2K1.data56, _root_.DLDS.Instances.K2_2K1.data57, _root_.DLDS.Instances.K2_2K1.data48, _root_.DLDS.Instances.E4.data41, _root_.DLDS.Instances.E3.data29, _root_.DLDS.Instances.K2_2K1.data60, _root_.DLDS.Instances.K2_2K1.data61, _root_.DLDS.Instances.K2_2K1.data62, _root_.DLDS.Instances.K2_2K1.data63, _root_.DLDS.Instances.E3.data31, _root_.DLDS.Instances.E3.data7]

end DLDS.Instances.K2_2K1
