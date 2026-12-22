import DLDS.Instances.Star.ProofTree
import DLDS.NonHamiltonicity.ContextClosure

 

 
open DLDS.Flow.Semantic DLDS.Flow.GridCertificateSoundness
open DLDS.NonHamiltonicity.Constructions.HamiltonianEncoding
namespace DLDS.Instances.Validation
set_option maxRecDepth 100000
set_option maxHeartbeats 0


def _root_.DLDS.Instances.E3.term0 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E3.data11


def _root_.DLDS.Instances.E3.term1 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E3.data22

def _root_.DLDS.Instances.E3.term2 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E3.data23
def _root_.DLDS.Instances.E3.term3 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E3.data0
def _root_.DLDS.Instances.E3.term4 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data0 _root_.DLDS.Instances.E3.data13 _root_.DLDS.Instances.E3.term2 _root_.DLDS.Instances.E3.term3
def _root_.DLDS.Instances.E3.term5 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data13 _root_.DLDS.Instances.E3.data21 _root_.DLDS.Instances.E3.term1 _root_.DLDS.Instances.E3.term4

def _root_.DLDS.Instances.E3.term6 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E3.data24
def _root_.DLDS.Instances.E3.term7 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data0 _root_.DLDS.Instances.E3.data15 _root_.DLDS.Instances.E3.term6 _root_.DLDS.Instances.E3.term3
def _root_.DLDS.Instances.E3.term8 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data15 _root_.DLDS.Instances.E3.data20 _root_.DLDS.Instances.E3.term5 _root_.DLDS.Instances.E3.term7

def _root_.DLDS.Instances.E3.term9 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E3.data25
def _root_.DLDS.Instances.E3.term10 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data0 _root_.DLDS.Instances.E3.data17 _root_.DLDS.Instances.E3.term9 _root_.DLDS.Instances.E3.term3
def _root_.DLDS.Instances.E3.term11 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data17 _root_.DLDS.Instances.E3.data19 _root_.DLDS.Instances.E3.term8 _root_.DLDS.Instances.E3.term10
def _root_.DLDS.Instances.E3.term12 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E3.data18
def _root_.DLDS.Instances.E3.term13 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data18 _root_.DLDS.Instances.E3.data1 _root_.DLDS.Instances.E3.term11 _root_.DLDS.Instances.E3.term12
def _root_.DLDS.Instances.E3.term14 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data0 _root_.DLDS.Instances.E3.data1 _root_.DLDS.Instances.E3.term13
def _root_.DLDS.Instances.E3.term15 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data2 _root_.DLDS.Instances.E3.data10 _root_.DLDS.Instances.E3.term0 _root_.DLDS.Instances.E3.term14

def _root_.DLDS.Instances.E3.term16 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E3.data26
def _root_.DLDS.Instances.E3.term17 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E3.data3
def _root_.DLDS.Instances.E3.term18 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data3 _root_.DLDS.Instances.E3.data13 _root_.DLDS.Instances.E3.term16 _root_.DLDS.Instances.E3.term17
def _root_.DLDS.Instances.E3.term19 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data13 _root_.DLDS.Instances.E3.data21 _root_.DLDS.Instances.E3.term1 _root_.DLDS.Instances.E3.term18

def _root_.DLDS.Instances.E3.term20 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E3.data27
def _root_.DLDS.Instances.E3.term21 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data3 _root_.DLDS.Instances.E3.data15 _root_.DLDS.Instances.E3.term20 _root_.DLDS.Instances.E3.term17
def _root_.DLDS.Instances.E3.term22 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data15 _root_.DLDS.Instances.E3.data20 _root_.DLDS.Instances.E3.term19 _root_.DLDS.Instances.E3.term21

def _root_.DLDS.Instances.E3.term23 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E3.data28
def _root_.DLDS.Instances.E3.term24 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data3 _root_.DLDS.Instances.E3.data17 _root_.DLDS.Instances.E3.term23 _root_.DLDS.Instances.E3.term17
private def _root_.DLDS.Instances.E3.term25 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data17 _root_.DLDS.Instances.E3.data19 _root_.DLDS.Instances.E3.term22 _root_.DLDS.Instances.E3.term24
private def _root_.DLDS.Instances.E3.term26 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data18 _root_.DLDS.Instances.E3.data1 DLDS.Instances.E3.term25 _root_.DLDS.Instances.E3.term12
private def _root_.DLDS.Instances.E3.term27 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data3 _root_.DLDS.Instances.E3.data1 DLDS.Instances.E3.term26
private def _root_.DLDS.Instances.E3.term28 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data4 _root_.DLDS.Instances.E3.data9 _root_.DLDS.Instances.E3.term15 DLDS.Instances.E3.term27

def _root_.DLDS.Instances.E3.term29 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E3.data29
def _root_.DLDS.Instances.E3.term30 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E3.data5
def _root_.DLDS.Instances.E3.term31 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data5 _root_.DLDS.Instances.E3.data13 _root_.DLDS.Instances.E3.term29 _root_.DLDS.Instances.E3.term30
def _root_.DLDS.Instances.E3.term32 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data13 _root_.DLDS.Instances.E3.data21 _root_.DLDS.Instances.E3.term1 _root_.DLDS.Instances.E3.term31

def _root_.DLDS.Instances.E3.term33 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E3.data30
def _root_.DLDS.Instances.E3.term34 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data5 _root_.DLDS.Instances.E3.data15 _root_.DLDS.Instances.E3.term33 _root_.DLDS.Instances.E3.term30
private def _root_.DLDS.Instances.E3.term35 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data15 _root_.DLDS.Instances.E3.data20 _root_.DLDS.Instances.E3.term32 _root_.DLDS.Instances.E3.term34

def _root_.DLDS.Instances.E3.term36 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E3.data31
def _root_.DLDS.Instances.E3.term37 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data5 _root_.DLDS.Instances.E3.data17 _root_.DLDS.Instances.E3.term36 _root_.DLDS.Instances.E3.term30
private def _root_.DLDS.Instances.E3.term38 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data17 _root_.DLDS.Instances.E3.data19 DLDS.Instances.E3.term35 _root_.DLDS.Instances.E3.term37
private def _root_.DLDS.Instances.E3.term39 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data18 _root_.DLDS.Instances.E3.data1 DLDS.Instances.E3.term38 _root_.DLDS.Instances.E3.term12
private def _root_.DLDS.Instances.E3.term40 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data5 _root_.DLDS.Instances.E3.data1 DLDS.Instances.E3.term39
private def _root_.DLDS.Instances.E3.term41 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data6 _root_.DLDS.Instances.E3.data8 DLDS.Instances.E3.term28 DLDS.Instances.E3.term40
def _root_.DLDS.Instances.E3.term42 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E3.data7
private def _root_.DLDS.Instances.E3.term43 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data7 _root_.DLDS.Instances.E3.data1 DLDS.Instances.E3.term41 _root_.DLDS.Instances.E3.term42
def _root_.DLDS.Instances.E3.body : DLDS.NaturalDeduction.Tree := DLDS.Instances.E3.term43
def _root_.DLDS.Instances.E3.tree : DLDS.NaturalDeduction.Tree := closeDependencies DLDS.Instances.E3.body


def _root_.DLDS.Instances.E4.term0 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E4.data14


def _root_.DLDS.Instances.E4.term1 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E4.data28

def _root_.DLDS.Instances.E4.term2 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E4.data29
def _root_.DLDS.Instances.E4.term3 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E4.data0
def _root_.DLDS.Instances.E4.term4 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E4.data0 _root_.DLDS.Instances.E4.data16 _root_.DLDS.Instances.E4.term2 _root_.DLDS.Instances.E4.term3
def _root_.DLDS.Instances.E4.term5 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E4.data16 _root_.DLDS.Instances.E3.data22 _root_.DLDS.Instances.E4.term1 _root_.DLDS.Instances.E4.term4

def _root_.DLDS.Instances.E4.term6 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E4.data30
def _root_.DLDS.Instances.E4.term7 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E4.data0 _root_.DLDS.Instances.E3.data13 _root_.DLDS.Instances.E4.term6 _root_.DLDS.Instances.E4.term3
def _root_.DLDS.Instances.E4.term8 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data13 _root_.DLDS.Instances.E3.data21 _root_.DLDS.Instances.E4.term5 _root_.DLDS.Instances.E4.term7

def _root_.DLDS.Instances.E4.term9 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E4.data31
def _root_.DLDS.Instances.E4.term10 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E4.data0 _root_.DLDS.Instances.E3.data15 _root_.DLDS.Instances.E4.term9 _root_.DLDS.Instances.E4.term3
def _root_.DLDS.Instances.E4.term11 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data15 _root_.DLDS.Instances.E3.data20 _root_.DLDS.Instances.E4.term8 _root_.DLDS.Instances.E4.term10

def _root_.DLDS.Instances.E4.term12 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E4.data32
def _root_.DLDS.Instances.E4.term13 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E4.data0 _root_.DLDS.Instances.E3.data17 _root_.DLDS.Instances.E4.term12 _root_.DLDS.Instances.E4.term3
def _root_.DLDS.Instances.E4.term14 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data17 _root_.DLDS.Instances.E3.data19 _root_.DLDS.Instances.E4.term11 _root_.DLDS.Instances.E4.term13

def _root_.DLDS.Instances.E4.term16 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data18 _root_.DLDS.Instances.E3.data1 _root_.DLDS.Instances.E4.term14 _root_.DLDS.Instances.E3.term12
def _root_.DLDS.Instances.E4.term17 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E4.data0 _root_.DLDS.Instances.E3.data1 _root_.DLDS.Instances.E4.term16
def _root_.DLDS.Instances.E4.term18 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E4.data2 _root_.DLDS.Instances.E3.data11 _root_.DLDS.Instances.E4.term0 _root_.DLDS.Instances.E4.term17

def _root_.DLDS.Instances.E4.term19 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E4.data33

def _root_.DLDS.Instances.E4.term21 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data0 _root_.DLDS.Instances.E4.data16 _root_.DLDS.Instances.E4.term19 _root_.DLDS.Instances.E3.term3
def _root_.DLDS.Instances.E4.term22 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E4.data16 _root_.DLDS.Instances.E3.data22 _root_.DLDS.Instances.E4.term1 _root_.DLDS.Instances.E4.term21


def _root_.DLDS.Instances.E4.term25 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data13 _root_.DLDS.Instances.E3.data21 _root_.DLDS.Instances.E4.term22 _root_.DLDS.Instances.E3.term4


def _root_.DLDS.Instances.E4.term28 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data15 _root_.DLDS.Instances.E3.data20 _root_.DLDS.Instances.E4.term25 _root_.DLDS.Instances.E3.term7


def _root_.DLDS.Instances.E4.term31 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data17 _root_.DLDS.Instances.E3.data19 _root_.DLDS.Instances.E4.term28 _root_.DLDS.Instances.E3.term10
def _root_.DLDS.Instances.E4.term32 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data18 _root_.DLDS.Instances.E3.data1 _root_.DLDS.Instances.E4.term31 _root_.DLDS.Instances.E3.term12
def _root_.DLDS.Instances.E4.term33 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data0 _root_.DLDS.Instances.E3.data1 _root_.DLDS.Instances.E4.term32
def _root_.DLDS.Instances.E4.term34 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data2 _root_.DLDS.Instances.E3.data10 _root_.DLDS.Instances.E4.term18 _root_.DLDS.Instances.E4.term33

def _root_.DLDS.Instances.E4.term35 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E4.data37

def _root_.DLDS.Instances.E4.term37 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data3 _root_.DLDS.Instances.E4.data16 _root_.DLDS.Instances.E4.term35 _root_.DLDS.Instances.E3.term17
def _root_.DLDS.Instances.E4.term38 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E4.data16 _root_.DLDS.Instances.E3.data22 _root_.DLDS.Instances.E4.term1 _root_.DLDS.Instances.E4.term37


def _root_.DLDS.Instances.E4.term41 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data13 _root_.DLDS.Instances.E3.data21 _root_.DLDS.Instances.E4.term38 _root_.DLDS.Instances.E3.term18


def _root_.DLDS.Instances.E4.term44 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data15 _root_.DLDS.Instances.E3.data20 _root_.DLDS.Instances.E4.term41 _root_.DLDS.Instances.E3.term21


private def _root_.DLDS.Instances.E4.term47 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data17 _root_.DLDS.Instances.E3.data19 _root_.DLDS.Instances.E4.term44 _root_.DLDS.Instances.E3.term24
private def _root_.DLDS.Instances.E4.term48 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data18 _root_.DLDS.Instances.E3.data1 DLDS.Instances.E4.term47 _root_.DLDS.Instances.E3.term12
private def _root_.DLDS.Instances.E4.term49 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data3 _root_.DLDS.Instances.E3.data1 DLDS.Instances.E4.term48
private def _root_.DLDS.Instances.E4.term50 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data4 _root_.DLDS.Instances.E3.data9 _root_.DLDS.Instances.E4.term34 DLDS.Instances.E4.term49

def _root_.DLDS.Instances.E4.term51 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E4.data41

def _root_.DLDS.Instances.E4.term53 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data5 _root_.DLDS.Instances.E4.data16 _root_.DLDS.Instances.E4.term51 _root_.DLDS.Instances.E3.term30
def _root_.DLDS.Instances.E4.term54 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E4.data16 _root_.DLDS.Instances.E3.data22 _root_.DLDS.Instances.E4.term1 _root_.DLDS.Instances.E4.term53


def _root_.DLDS.Instances.E4.term57 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data13 _root_.DLDS.Instances.E3.data21 _root_.DLDS.Instances.E4.term54 _root_.DLDS.Instances.E3.term31


private def _root_.DLDS.Instances.E4.term60 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data15 _root_.DLDS.Instances.E3.data20 _root_.DLDS.Instances.E4.term57 _root_.DLDS.Instances.E3.term34


private def _root_.DLDS.Instances.E4.term63 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data17 _root_.DLDS.Instances.E3.data19 DLDS.Instances.E4.term60 _root_.DLDS.Instances.E3.term37
private def _root_.DLDS.Instances.E4.term64 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data18 _root_.DLDS.Instances.E3.data1 DLDS.Instances.E4.term63 _root_.DLDS.Instances.E3.term12
private def _root_.DLDS.Instances.E4.term65 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data5 _root_.DLDS.Instances.E3.data1 DLDS.Instances.E4.term64
private def _root_.DLDS.Instances.E4.term66 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data6 _root_.DLDS.Instances.E3.data8 DLDS.Instances.E4.term50 DLDS.Instances.E4.term65

private def _root_.DLDS.Instances.E4.term68 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data7 _root_.DLDS.Instances.E3.data1 DLDS.Instances.E4.term66 _root_.DLDS.Instances.E3.term42
def _root_.DLDS.Instances.E4.body : DLDS.NaturalDeduction.Tree := DLDS.Instances.E4.term68
def _root_.DLDS.Instances.E4.tree : DLDS.NaturalDeduction.Tree := closeDependencies DLDS.Instances.E4.body


def _root_.DLDS.Instances.K2_K1.term23 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.K2_2K1.data52

def _root_.DLDS.Instances.K2_K1.term24 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.K2_2K1.data55
def _root_.DLDS.Instances.K2_K1.term25 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E3.data16
def _root_.DLDS.Instances.K2_K1.term26 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data16 _root_.DLDS.Instances.K2_2K1.data43 _root_.DLDS.Instances.K2_K1.term24 _root_.DLDS.Instances.K2_K1.term25
def _root_.DLDS.Instances.K2_K1.term27 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data43 _root_.DLDS.Instances.K2_2K1.data51 _root_.DLDS.Instances.K2_K1.term23 _root_.DLDS.Instances.K2_K1.term26

def _root_.DLDS.Instances.K2_K1.term28 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.K2_2K1.data56
def _root_.DLDS.Instances.K2_K1.term29 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data3 _root_.DLDS.Instances.K2_2K1.data45 _root_.DLDS.Instances.K2_K1.term28 _root_.DLDS.Instances.E3.term17
def _root_.DLDS.Instances.K2_K1.term30 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data45 _root_.DLDS.Instances.K2_2K1.data50 _root_.DLDS.Instances.K2_K1.term27 _root_.DLDS.Instances.K2_K1.term29

def _root_.DLDS.Instances.K2_K1.term31 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.K2_2K1.data57
def _root_.DLDS.Instances.K2_K1.term32 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data16 _root_.DLDS.Instances.K2_2K1.data47 _root_.DLDS.Instances.K2_K1.term31 _root_.DLDS.Instances.K2_K1.term25
def _root_.DLDS.Instances.K2_K1.term33 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data47 _root_.DLDS.Instances.K2_2K1.data49 _root_.DLDS.Instances.K2_K1.term30 _root_.DLDS.Instances.K2_K1.term32
def _root_.DLDS.Instances.K2_K1.term34 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.K2_2K1.data48
def _root_.DLDS.Instances.K2_K1.term35 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data48 _root_.DLDS.Instances.E3.data1 _root_.DLDS.Instances.K2_K1.term33 _root_.DLDS.Instances.K2_K1.term34
def _root_.DLDS.Instances.K2_K1.term36 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data16 _root_.DLDS.Instances.E3.data1 _root_.DLDS.Instances.K2_K1.term35
private def _root_.DLDS.Instances.K2_K1.term37 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data17 _root_.DLDS.Instances.E3.data19 _root_.DLDS.Instances.E3.term22 _root_.DLDS.Instances.K2_K1.term36
private def _root_.DLDS.Instances.K2_K1.term38 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data18 _root_.DLDS.Instances.E3.data1 DLDS.Instances.K2_K1.term37 _root_.DLDS.Instances.E3.term12
private def _root_.DLDS.Instances.K2_K1.term39 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data3 _root_.DLDS.Instances.E3.data1 DLDS.Instances.K2_K1.term38
private def _root_.DLDS.Instances.K2_K1.term40 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data4 _root_.DLDS.Instances.E3.data9 _root_.DLDS.Instances.E3.term15 DLDS.Instances.K2_K1.term39


def _root_.DLDS.Instances.K2_K1.term45 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.K2_2K1.data61
def _root_.DLDS.Instances.K2_K1.term46 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E3.data14
def _root_.DLDS.Instances.K2_K1.term47 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data14 _root_.DLDS.Instances.K2_2K1.data43 _root_.DLDS.Instances.K2_K1.term45 _root_.DLDS.Instances.K2_K1.term46
private def _root_.DLDS.Instances.K2_K1.term48 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data43 _root_.DLDS.Instances.K2_2K1.data51 _root_.DLDS.Instances.K2_K1.term23 _root_.DLDS.Instances.K2_K1.term47

def _root_.DLDS.Instances.K2_K1.term49 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.K2_2K1.data62
def _root_.DLDS.Instances.K2_K1.term50 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data14 _root_.DLDS.Instances.K2_2K1.data45 _root_.DLDS.Instances.K2_K1.term49 _root_.DLDS.Instances.K2_K1.term46
private def _root_.DLDS.Instances.K2_K1.term51 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data45 _root_.DLDS.Instances.K2_2K1.data50 DLDS.Instances.K2_K1.term48 _root_.DLDS.Instances.K2_K1.term50

def _root_.DLDS.Instances.K2_K1.term52 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.K2_2K1.data63
def _root_.DLDS.Instances.K2_K1.term53 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data5 _root_.DLDS.Instances.K2_2K1.data47 _root_.DLDS.Instances.K2_K1.term52 _root_.DLDS.Instances.E3.term30
private def _root_.DLDS.Instances.K2_K1.term54 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data47 _root_.DLDS.Instances.K2_2K1.data49 DLDS.Instances.K2_K1.term51 _root_.DLDS.Instances.K2_K1.term53
private def _root_.DLDS.Instances.K2_K1.term55 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data48 _root_.DLDS.Instances.E3.data1 DLDS.Instances.K2_K1.term54 _root_.DLDS.Instances.K2_K1.term34
private def _root_.DLDS.Instances.K2_K1.term56 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data14 _root_.DLDS.Instances.E3.data1 DLDS.Instances.K2_K1.term55
private def _root_.DLDS.Instances.K2_K1.term57 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data15 _root_.DLDS.Instances.E3.data20 _root_.DLDS.Instances.E3.term32 DLDS.Instances.K2_K1.term56


private def _root_.DLDS.Instances.K2_K1.term60 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data17 _root_.DLDS.Instances.E3.data19 DLDS.Instances.K2_K1.term57 _root_.DLDS.Instances.E3.term37
private def _root_.DLDS.Instances.K2_K1.term61 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data18 _root_.DLDS.Instances.E3.data1 DLDS.Instances.K2_K1.term60 _root_.DLDS.Instances.E3.term12
private def _root_.DLDS.Instances.K2_K1.term62 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data5 _root_.DLDS.Instances.E3.data1 DLDS.Instances.K2_K1.term61
private def _root_.DLDS.Instances.K2_K1.term63 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data6 _root_.DLDS.Instances.E3.data8 DLDS.Instances.K2_K1.term40 DLDS.Instances.K2_K1.term62

private def _root_.DLDS.Instances.K2_K1.term65 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data7 _root_.DLDS.Instances.E3.data1 DLDS.Instances.K2_K1.term63 _root_.DLDS.Instances.E3.term42
def _root_.DLDS.Instances.K2_K1.body : DLDS.NaturalDeduction.Tree := DLDS.Instances.K2_K1.term65
def _root_.DLDS.Instances.K2_K1.tree : DLDS.NaturalDeduction.Tree := closeDependencies DLDS.Instances.K2_K1.body


def _root_.DLDS.Instances.P3.term7 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.K3_K1.data50
def _root_.DLDS.Instances.P3.term8 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data0 _root_.DLDS.Instances.K2_2K1.data43 _root_.DLDS.Instances.P3.term7 _root_.DLDS.Instances.E3.term3
private def _root_.DLDS.Instances.P3.term9 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data43 _root_.DLDS.Instances.K2_2K1.data51 _root_.DLDS.Instances.K2_K1.term23 _root_.DLDS.Instances.P3.term8


private def _root_.DLDS.Instances.P3.term13 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data45 _root_.DLDS.Instances.K2_2K1.data50 DLDS.Instances.P3.term9 _root_.DLDS.Instances.K2_K1.term50


private def _root_.DLDS.Instances.P3.term14 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.P3.data39
def _root_.DLDS.Instances.P3.term15 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.K2_2K1.data46
private def _root_.DLDS.Instances.P3.term16 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data46 _root_.DLDS.Instances.K3_K1.data55 DLDS.Instances.P3.term14 _root_.DLDS.Instances.P3.term15

private def _root_.DLDS.Instances.P3.term17 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.P3.data40
private def _root_.DLDS.Instances.P3.term18 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data0 _root_.DLDS.Instances.K3_K1.data54 DLDS.Instances.P3.term17 _root_.DLDS.Instances.E3.term3
private def _root_.DLDS.Instances.P3.term19 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K3_K1.data54 _root_.DLDS.Instances.E3.data1 DLDS.Instances.P3.term16 DLDS.Instances.P3.term18
private def _root_.DLDS.Instances.P3.term20 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.K2_2K1.data46 _root_.DLDS.Instances.E3.data1 DLDS.Instances.P3.term19
private def _root_.DLDS.Instances.P3.term21 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data47 _root_.DLDS.Instances.K2_2K1.data49 DLDS.Instances.P3.term13 DLDS.Instances.P3.term20

private def _root_.DLDS.Instances.P3.term23 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data48 _root_.DLDS.Instances.E3.data1 DLDS.Instances.P3.term21 _root_.DLDS.Instances.K2_K1.term34
private def _root_.DLDS.Instances.P3.term24 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data14 _root_.DLDS.Instances.E3.data1 DLDS.Instances.P3.term23
private def _root_.DLDS.Instances.P3.term25 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data15 _root_.DLDS.Instances.E3.data20 _root_.DLDS.Instances.E3.term5 DLDS.Instances.P3.term24


private def _root_.DLDS.Instances.P3.term28 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data17 _root_.DLDS.Instances.E3.data19 DLDS.Instances.P3.term25 _root_.DLDS.Instances.E3.term10

private def _root_.DLDS.Instances.P3.term30 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data18 _root_.DLDS.Instances.E3.data1 DLDS.Instances.P3.term28 _root_.DLDS.Instances.E3.term12
private def _root_.DLDS.Instances.P3.term31 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data0 _root_.DLDS.Instances.E3.data1 DLDS.Instances.P3.term30
private def _root_.DLDS.Instances.P3.term32 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data2 _root_.DLDS.Instances.E3.data10 _root_.DLDS.Instances.E3.term0 DLDS.Instances.P3.term31

def _root_.DLDS.Instances.P3.term33 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.K3_K1.data77
def _root_.DLDS.Instances.P3.term34 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E3.data12
def _root_.DLDS.Instances.P3.term35 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data12 _root_.DLDS.Instances.K2_2K1.data43 _root_.DLDS.Instances.P3.term33 _root_.DLDS.Instances.P3.term34
private def _root_.DLDS.Instances.P3.term36 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data43 _root_.DLDS.Instances.K2_2K1.data51 _root_.DLDS.Instances.K2_K1.term23 _root_.DLDS.Instances.P3.term35


private def _root_.DLDS.Instances.P3.term40 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data45 _root_.DLDS.Instances.K2_2K1.data50 DLDS.Instances.P3.term36 _root_.DLDS.Instances.K2_K1.term29

def _root_.DLDS.Instances.P3.term41 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.P3.data44
def _root_.DLDS.Instances.P3.term42 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data12 _root_.DLDS.Instances.K2_2K1.data47 _root_.DLDS.Instances.P3.term41 _root_.DLDS.Instances.P3.term34
private def _root_.DLDS.Instances.P3.term43 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data47 _root_.DLDS.Instances.K2_2K1.data49 DLDS.Instances.P3.term40 _root_.DLDS.Instances.P3.term42
private def _root_.DLDS.Instances.P3.term44 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data48 _root_.DLDS.Instances.E3.data1 DLDS.Instances.P3.term43 _root_.DLDS.Instances.K2_K1.term34
private def _root_.DLDS.Instances.P3.term45 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data12 _root_.DLDS.Instances.E3.data1 DLDS.Instances.P3.term44
private def _root_.DLDS.Instances.P3.term46 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data13 _root_.DLDS.Instances.E3.data21 _root_.DLDS.Instances.E3.term1 DLDS.Instances.P3.term45


private def _root_.DLDS.Instances.P3.term49 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data15 _root_.DLDS.Instances.E3.data20 DLDS.Instances.P3.term46 _root_.DLDS.Instances.E3.term21


private def _root_.DLDS.Instances.P3.term60 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data17 _root_.DLDS.Instances.E3.data19 DLDS.Instances.P3.term49 _root_.DLDS.Instances.K2_K1.term36
private def _root_.DLDS.Instances.P3.term61 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data18 _root_.DLDS.Instances.E3.data1 DLDS.Instances.P3.term60 _root_.DLDS.Instances.E3.term12
private def _root_.DLDS.Instances.P3.term62 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data3 _root_.DLDS.Instances.E3.data1 DLDS.Instances.P3.term61
private def _root_.DLDS.Instances.P3.term63 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data4 _root_.DLDS.Instances.E3.data9 DLDS.Instances.P3.term32 DLDS.Instances.P3.term62


private def _root_.DLDS.Instances.P3.term68 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.P3.data51
def _root_.DLDS.Instances.P3.term69 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.K2_2K1.data42
private def _root_.DLDS.Instances.P3.term70 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data42 _root_.DLDS.Instances.K3_K1.data59 DLDS.Instances.P3.term68 _root_.DLDS.Instances.P3.term69

private def _root_.DLDS.Instances.P3.term71 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.P3.data52
private def _root_.DLDS.Instances.P3.term72 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data5 _root_.DLDS.Instances.K3_K1.data58 DLDS.Instances.P3.term71 _root_.DLDS.Instances.E3.term30
private def _root_.DLDS.Instances.P3.term73 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K3_K1.data58 _root_.DLDS.Instances.E3.data1 DLDS.Instances.P3.term70 DLDS.Instances.P3.term72
private def _root_.DLDS.Instances.P3.term74 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.K2_2K1.data42 _root_.DLDS.Instances.E3.data1 DLDS.Instances.P3.term73
private def _root_.DLDS.Instances.P3.term75 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data43 _root_.DLDS.Instances.K2_2K1.data51 _root_.DLDS.Instances.K2_K1.term23 DLDS.Instances.P3.term74
private def _root_.DLDS.Instances.P3.term76 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data45 _root_.DLDS.Instances.K2_2K1.data50 DLDS.Instances.P3.term75 _root_.DLDS.Instances.K2_K1.term50


private def _root_.DLDS.Instances.P3.term79 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data47 _root_.DLDS.Instances.K2_2K1.data49 DLDS.Instances.P3.term76 _root_.DLDS.Instances.K2_K1.term53
private def _root_.DLDS.Instances.P3.term80 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data48 _root_.DLDS.Instances.E3.data1 DLDS.Instances.P3.term79 _root_.DLDS.Instances.K2_K1.term34
private def _root_.DLDS.Instances.P3.term81 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data14 _root_.DLDS.Instances.E3.data1 DLDS.Instances.P3.term80
private def _root_.DLDS.Instances.P3.term82 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data15 _root_.DLDS.Instances.E3.data20 _root_.DLDS.Instances.E3.term32 DLDS.Instances.P3.term81


private def _root_.DLDS.Instances.P3.term85 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data17 _root_.DLDS.Instances.E3.data19 DLDS.Instances.P3.term82 _root_.DLDS.Instances.E3.term37
private def _root_.DLDS.Instances.P3.term86 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data18 _root_.DLDS.Instances.E3.data1 DLDS.Instances.P3.term85 _root_.DLDS.Instances.E3.term12
private def _root_.DLDS.Instances.P3.term87 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data5 _root_.DLDS.Instances.E3.data1 DLDS.Instances.P3.term86
private def _root_.DLDS.Instances.P3.term88 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data6 _root_.DLDS.Instances.E3.data8 DLDS.Instances.P3.term63 DLDS.Instances.P3.term87

private def _root_.DLDS.Instances.P3.term90 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data7 _root_.DLDS.Instances.E3.data1 DLDS.Instances.P3.term88 _root_.DLDS.Instances.E3.term42
def _root_.DLDS.Instances.P3.body : DLDS.NaturalDeduction.Tree := DLDS.Instances.P3.term90
def _root_.DLDS.Instances.P3.tree : DLDS.NaturalDeduction.Tree := closeDependencies DLDS.Instances.P3.body


def _root_.DLDS.Instances.K2_2K1.term45 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.K2_2K1.data53

def _root_.DLDS.Instances.K2_2K1.term46 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.K2_2K1.data54

def _root_.DLDS.Instances.K2_2K1.term48 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data16 _root_.DLDS.Instances.K2_2K1.data41 _root_.DLDS.Instances.K2_2K1.term46 _root_.DLDS.Instances.K2_K1.term25
def _root_.DLDS.Instances.K2_2K1.term49 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data41 _root_.DLDS.Instances.K2_2K1.data52 _root_.DLDS.Instances.K2_2K1.term45 _root_.DLDS.Instances.K2_2K1.term48


def _root_.DLDS.Instances.K2_2K1.term52 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data43 _root_.DLDS.Instances.K2_2K1.data51 _root_.DLDS.Instances.K2_2K1.term49 _root_.DLDS.Instances.K2_K1.term26


def _root_.DLDS.Instances.K2_2K1.term55 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data45 _root_.DLDS.Instances.K2_2K1.data50 _root_.DLDS.Instances.K2_2K1.term52 _root_.DLDS.Instances.K2_K1.term29


def _root_.DLDS.Instances.K2_2K1.term58 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data47 _root_.DLDS.Instances.K2_2K1.data49 _root_.DLDS.Instances.K2_2K1.term55 _root_.DLDS.Instances.K2_K1.term32

def _root_.DLDS.Instances.K2_2K1.term60 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data48 _root_.DLDS.Instances.E3.data1 _root_.DLDS.Instances.K2_2K1.term58 _root_.DLDS.Instances.K2_K1.term34
def _root_.DLDS.Instances.K2_2K1.term61 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data16 _root_.DLDS.Instances.E3.data1 _root_.DLDS.Instances.K2_2K1.term60
def _root_.DLDS.Instances.K2_2K1.term62 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data17 _root_.DLDS.Instances.E3.data19 _root_.DLDS.Instances.E4.term44 _root_.DLDS.Instances.K2_2K1.term61
def _root_.DLDS.Instances.K2_2K1.term63 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data18 _root_.DLDS.Instances.E3.data1 _root_.DLDS.Instances.K2_2K1.term62 _root_.DLDS.Instances.E3.term12
def _root_.DLDS.Instances.K2_2K1.term64 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data3 _root_.DLDS.Instances.E3.data1 _root_.DLDS.Instances.K2_2K1.term63
private def _root_.DLDS.Instances.K2_2K1.term65 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data4 _root_.DLDS.Instances.E3.data9 _root_.DLDS.Instances.E4.term34 _root_.DLDS.Instances.K2_2K1.term64


def _root_.DLDS.Instances.K2_2K1.term73 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.K2_2K1.data60

def _root_.DLDS.Instances.K2_2K1.term75 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data14 _root_.DLDS.Instances.K2_2K1.data41 _root_.DLDS.Instances.K2_2K1.term73 _root_.DLDS.Instances.K2_K1.term46
def _root_.DLDS.Instances.K2_2K1.term76 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data41 _root_.DLDS.Instances.K2_2K1.data52 _root_.DLDS.Instances.K2_2K1.term45 _root_.DLDS.Instances.K2_2K1.term75


def _root_.DLDS.Instances.K2_2K1.term79 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data43 _root_.DLDS.Instances.K2_2K1.data51 _root_.DLDS.Instances.K2_2K1.term76 _root_.DLDS.Instances.K2_K1.term47


def _root_.DLDS.Instances.K2_2K1.term82 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data45 _root_.DLDS.Instances.K2_2K1.data50 _root_.DLDS.Instances.K2_2K1.term79 _root_.DLDS.Instances.K2_K1.term50


def _root_.DLDS.Instances.K2_2K1.term85 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data47 _root_.DLDS.Instances.K2_2K1.data49 _root_.DLDS.Instances.K2_2K1.term82 _root_.DLDS.Instances.K2_K1.term53
def _root_.DLDS.Instances.K2_2K1.term86 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data48 _root_.DLDS.Instances.E3.data1 _root_.DLDS.Instances.K2_2K1.term85 _root_.DLDS.Instances.K2_K1.term34
def _root_.DLDS.Instances.K2_2K1.term87 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data14 _root_.DLDS.Instances.E3.data1 _root_.DLDS.Instances.K2_2K1.term86
def _root_.DLDS.Instances.K2_2K1.term88 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data15 _root_.DLDS.Instances.E3.data20 _root_.DLDS.Instances.E4.term57 _root_.DLDS.Instances.K2_2K1.term87


def _root_.DLDS.Instances.K2_2K1.term91 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data17 _root_.DLDS.Instances.E3.data19 _root_.DLDS.Instances.K2_2K1.term88 _root_.DLDS.Instances.E3.term37
def _root_.DLDS.Instances.K2_2K1.term92 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data18 _root_.DLDS.Instances.E3.data1 _root_.DLDS.Instances.K2_2K1.term91 _root_.DLDS.Instances.E3.term12
def _root_.DLDS.Instances.K2_2K1.term93 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data5 _root_.DLDS.Instances.E3.data1 _root_.DLDS.Instances.K2_2K1.term92
private def _root_.DLDS.Instances.K2_2K1.term94 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data6 _root_.DLDS.Instances.E3.data8 DLDS.Instances.K2_2K1.term65 _root_.DLDS.Instances.K2_2K1.term93

private def _root_.DLDS.Instances.K2_2K1.term96 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data7 _root_.DLDS.Instances.E3.data1 DLDS.Instances.K2_2K1.term94 _root_.DLDS.Instances.E3.term42
def _root_.DLDS.Instances.K2_2K1.body : DLDS.NaturalDeduction.Tree := DLDS.Instances.K2_2K1.term96
def _root_.DLDS.Instances.K2_2K1.tree : DLDS.NaturalDeduction.Tree := closeDependencies DLDS.Instances.K2_2K1.body


def _root_.DLDS.Instances.TwoK2.term7 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.P4.data44
def _root_.DLDS.Instances.TwoK2.term8 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E4.data0 _root_.DLDS.Instances.K2_2K1.data41 _root_.DLDS.Instances.TwoK2.term7 _root_.DLDS.Instances.E4.term3
def _root_.DLDS.Instances.TwoK2.term9 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data41 _root_.DLDS.Instances.K2_2K1.data52 _root_.DLDS.Instances.K2_2K1.term45 _root_.DLDS.Instances.TwoK2.term8


def _root_.DLDS.Instances.TwoK2.term13 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data43 _root_.DLDS.Instances.K2_2K1.data51 _root_.DLDS.Instances.TwoK2.term9 _root_.DLDS.Instances.P3.term35

def _root_.DLDS.Instances.TwoK2.term14 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.Star.data89
def _root_.DLDS.Instances.TwoK2.term15 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data12 _root_.DLDS.Instances.K2_2K1.data45 _root_.DLDS.Instances.TwoK2.term14 _root_.DLDS.Instances.P3.term34
private def _root_.DLDS.Instances.TwoK2.term16 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data45 _root_.DLDS.Instances.K2_2K1.data50 _root_.DLDS.Instances.TwoK2.term13 _root_.DLDS.Instances.TwoK2.term15


private def _root_.DLDS.Instances.TwoK2.term19 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data47 _root_.DLDS.Instances.K2_2K1.data49 DLDS.Instances.TwoK2.term16 _root_.DLDS.Instances.P3.term42

private def _root_.DLDS.Instances.TwoK2.term21 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data48 _root_.DLDS.Instances.E3.data1 DLDS.Instances.TwoK2.term19 _root_.DLDS.Instances.K2_K1.term34
private def _root_.DLDS.Instances.TwoK2.term22 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data12 _root_.DLDS.Instances.E3.data1 DLDS.Instances.TwoK2.term21
private def _root_.DLDS.Instances.TwoK2.term23 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data13 _root_.DLDS.Instances.E3.data21 _root_.DLDS.Instances.E4.term5 DLDS.Instances.TwoK2.term22


private def _root_.DLDS.Instances.TwoK2.term26 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data15 _root_.DLDS.Instances.E3.data20 DLDS.Instances.TwoK2.term23 _root_.DLDS.Instances.E4.term10


private def _root_.DLDS.Instances.TwoK2.term29 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data17 _root_.DLDS.Instances.E3.data19 DLDS.Instances.TwoK2.term26 _root_.DLDS.Instances.E4.term13

private def _root_.DLDS.Instances.TwoK2.term31 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data18 _root_.DLDS.Instances.E3.data1 DLDS.Instances.TwoK2.term29 _root_.DLDS.Instances.E3.term12
private def _root_.DLDS.Instances.TwoK2.term32 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E4.data0 _root_.DLDS.Instances.E3.data1 DLDS.Instances.TwoK2.term31
private def _root_.DLDS.Instances.TwoK2.term33 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E4.data2 _root_.DLDS.Instances.E3.data11 _root_.DLDS.Instances.E4.term0 DLDS.Instances.TwoK2.term32

def _root_.DLDS.Instances.TwoK2.term34 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.P4.data70
def _root_.DLDS.Instances.TwoK2.term35 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.E4.data15
def _root_.DLDS.Instances.TwoK2.term36 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E4.data15 _root_.DLDS.Instances.K2_2K1.data41 _root_.DLDS.Instances.TwoK2.term34 _root_.DLDS.Instances.TwoK2.term35
def _root_.DLDS.Instances.TwoK2.term37 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data41 _root_.DLDS.Instances.K2_2K1.data52 _root_.DLDS.Instances.K2_2K1.term45 _root_.DLDS.Instances.TwoK2.term36


def _root_.DLDS.Instances.TwoK2.term41 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data43 _root_.DLDS.Instances.K2_2K1.data51 _root_.DLDS.Instances.TwoK2.term37 _root_.DLDS.Instances.P3.term8

def _root_.DLDS.Instances.TwoK2.term42 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.P4.data72
def _root_.DLDS.Instances.TwoK2.term43 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E4.data15 _root_.DLDS.Instances.K2_2K1.data45 _root_.DLDS.Instances.TwoK2.term42 _root_.DLDS.Instances.TwoK2.term35
def _root_.DLDS.Instances.TwoK2.term44 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data45 _root_.DLDS.Instances.K2_2K1.data50 _root_.DLDS.Instances.TwoK2.term41 _root_.DLDS.Instances.TwoK2.term43

def _root_.DLDS.Instances.TwoK2.term45 : DLDS.NaturalDeduction.Tree := .hyp _root_.DLDS.Instances.P4.data73
def _root_.DLDS.Instances.TwoK2.term46 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E4.data15 _root_.DLDS.Instances.K2_2K1.data47 _root_.DLDS.Instances.TwoK2.term45 _root_.DLDS.Instances.TwoK2.term35
def _root_.DLDS.Instances.TwoK2.term47 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data47 _root_.DLDS.Instances.K2_2K1.data49 _root_.DLDS.Instances.TwoK2.term44 _root_.DLDS.Instances.TwoK2.term46
def _root_.DLDS.Instances.TwoK2.term48 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.K2_2K1.data48 _root_.DLDS.Instances.E3.data1 _root_.DLDS.Instances.TwoK2.term47 _root_.DLDS.Instances.K2_K1.term34
def _root_.DLDS.Instances.TwoK2.term49 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E4.data15 _root_.DLDS.Instances.E3.data1 _root_.DLDS.Instances.TwoK2.term48
def _root_.DLDS.Instances.TwoK2.term50 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E4.data16 _root_.DLDS.Instances.E3.data22 _root_.DLDS.Instances.E4.term1 _root_.DLDS.Instances.TwoK2.term49


def _root_.DLDS.Instances.TwoK2.term53 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data13 _root_.DLDS.Instances.E3.data21 _root_.DLDS.Instances.TwoK2.term50 _root_.DLDS.Instances.E3.term4


private def _root_.DLDS.Instances.TwoK2.term56 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data15 _root_.DLDS.Instances.E3.data20 _root_.DLDS.Instances.TwoK2.term53 _root_.DLDS.Instances.E3.term7


private def _root_.DLDS.Instances.TwoK2.term59 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data17 _root_.DLDS.Instances.E3.data19 DLDS.Instances.TwoK2.term56 _root_.DLDS.Instances.E3.term10
private def _root_.DLDS.Instances.TwoK2.term60 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data18 _root_.DLDS.Instances.E3.data1 DLDS.Instances.TwoK2.term59 _root_.DLDS.Instances.E3.term12
private def _root_.DLDS.Instances.TwoK2.term61 : DLDS.NaturalDeduction.Tree := .intro _root_.DLDS.Instances.E3.data0 _root_.DLDS.Instances.E3.data1 DLDS.Instances.TwoK2.term60
private def _root_.DLDS.Instances.TwoK2.term62 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data2 _root_.DLDS.Instances.E3.data10 DLDS.Instances.TwoK2.term33 DLDS.Instances.TwoK2.term61


private def _root_.DLDS.Instances.TwoK2.term91 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data4 _root_.DLDS.Instances.E3.data9 DLDS.Instances.TwoK2.term62 _root_.DLDS.Instances.K2_2K1.term64


private def _root_.DLDS.Instances.TwoK2.term120 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data6 _root_.DLDS.Instances.E3.data8 DLDS.Instances.TwoK2.term91 _root_.DLDS.Instances.K2_2K1.term93

private def _root_.DLDS.Instances.TwoK2.term122 : DLDS.NaturalDeduction.Tree := .elim _root_.DLDS.Instances.E3.data7 _root_.DLDS.Instances.E3.data1 DLDS.Instances.TwoK2.term120 _root_.DLDS.Instances.E3.term42
def _root_.DLDS.Instances.TwoK2.body : DLDS.NaturalDeduction.Tree := DLDS.Instances.TwoK2.term122
def _root_.DLDS.Instances.TwoK2.tree : DLDS.NaturalDeduction.Tree := closeDependencies DLDS.Instances.TwoK2.body
end DLDS.Instances.Validation
