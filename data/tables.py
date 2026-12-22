"""Regenerate one table from the proof inputs and the compiled measurement executable."""
import collections
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / ".lake/build/bin/measure"
REGISTERED = [
    ("E3", "E3", "E3"), ("K2+K1", "K2_K1", "K2_K1"), ("P3", "P3", "P3"),
    ("E4", "E4", "E4"), ("K2+2K1", "K2_2K1", "K2_2K1"), ("2K2", "2K2", "TwoK2"),
    ("P3+K1", "P3_K1", "P3_K1"), ("P4", "P4", "P4"), ("K1,3", "K1_3", "Star"),
    ("K3+K1", "K3_K1", "K3_K1"), ("Paw", "paw", "Paw")]
FIVE = ["E5", "K2+3K1", "P3+2K1", "2K2+K1", "P5"]
PLAN = json.loads((ROOT / "inputs/inputs.json").read_text())
CENSUS = [k for _, s, k in PLAN if s == "census"]
TABLES = ("rules", "instances", "resources", "oracle", "two-chains", "factored", "sharing", "path-multiplicity", "single-facts")

def observed(mode, series, key, *, events=None):
    args = [BINARY, mode, series, key]
    if events is None:
        return json.loads(subprocess.check_output(args, cwd=ROOT))
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as stream:
        json.dump(events, stream, separators=(",", ":"))
        stream.flush()
        env = {**os.environ, "DLDS_CENSUS_INPUT": stream.name}
        return json.loads(subprocess.check_output(args, cwd=ROOT, env=env))

def data(name):
    rows = []
    def add(key, fn, columns):
        value = fn()
        rows.append([key, *(value[k] for k in columns)])
    if name == "rules":
        catalogue = observed("catalogue","rules","all")
        counts = collections.Counter()
        for key in CENSUS:
            fields = observed("compact","census",key)
            counts.update(observed("schemas","census",key,events=fields))
        for rule, group in catalogue:
            rows.append(["rule",group,rule,counts[rule]])
        for group in dict.fromkeys(v for _,v in catalogue):
            names = [r for r,g in catalogue if g==group]
            rows.append(["type",group,len(names),sum(counts[r] for r in names)])
        rows.extend([["catalogue","all",len(catalogue),sum(counts[r] for r,_ in catalogue)],
                     ["observed","all",sum(counts[r]>0 for r,_ in catalogue),sum(counts[r] for r,_ in catalogue)]])
        for r in sorted(counts.keys()-{r for r,_ in catalogue}):
            rows.append(["extension","extension",r,counts[r]])
        return ["kind","type","name_or_count","merges"],rows
    if name in ("instances","resources"):
        cols = ("nodes","vertices","edges","ancestors","entries","routes") if name=="instances" else ("positions","route_tests","bits","checker_steps")
        for title,stem,_ in REGISTERED:
            add(title,lambda:observed("compact","census","registered-"+stem),cols)
        if name == "instances":
            if not observed("hamiltonian","graph","diamond"):
                raise ValueError("the diamond graph yielded a non-Hamiltonicity proof")
            for key in FIVE:
                add(key,lambda:observed("graph","five",key),("nodes","vertices","edges","ancestors","productions","routes"))
    elif name == "oracle":
        cols=("positions","gates","wires","bits","marked","values")
        for title,series,key in [(n,"census","registered-"+k) for n,k,_ in REGISTERED]+[(k,"five",k) for k in FIVE]:
            def count():
                v=observed("oracle",series,key)
                if title in ("K3+K1","Paw") and observed("oracle",series,key)!=v:
                    raise ValueError("oracle counts differ for "+title)
                return {**v,"bits":"","marked":"","values":""}
            add(title,count,cols)
        add("minimal search",lambda:{"positions":"",**observed("grid","search","minimal")},cols)
    elif name=="two-chains":
        cols=("nodes","routes","longest","filtered_routes","filtered_longest","maxEntries")
        for k in map(str,range(1,7)):
            add(k,lambda:{**observed("compact","chain",k),"maxEntries":observed("factored","chain",k)["maxEntries"]},cols)
    elif name=="factored":
        cols=("routes","entries","maxRoutes","maxEntries","fullDepBits","depBits")
        for title,_,key in REGISTERED:
            add(title,lambda:observed("factored","registered",key),cols)
    elif name=="sharing":
        cols=("nodes","vertices","routes","bits","complete_routes","complete_ancestors")
        for k in map(str,range(2,6)):
            def sharing():
                v=observed("addresses","sharing",k)
                return {**observed("compact","sharing",k),"complete_routes":v[4],"complete_ancestors":v[2]}
            add(k,sharing,cols)
    elif name=="path-multiplicity":
        cols=("multiplicity",)
        inputs=[(n,"census","registered-"+k) for n,k,_ in REGISTERED]+[(k,"five",k) for k in FIVE]
        for series,hi in [("sharing",5),("chain",6),("clique",3)]:
            inputs.extend((series+" "+str(i),series,str(i)) for i in range(hi+1))
        for title,series,key in inputs:
            add(title,lambda:{"multiplicity":observed("words",series,key)},cols)
    elif name=="single-facts":
        cols=("passed","tested","inputs_passing")
        total=passed=0
        for _,series,key in PLAN:
            v=observed("addresses",series,key)
            if series=="enum":
                passed+=v["passed"];total+=v["total"]
            else:
                passed+=v[6];total+=1
        rows.append(["complete addresses",passed,total,"All public input groups" if passed==total else "See input observations"])
        registered=[(title,observed("registered","census","registered-"+k)) for title,k,_ in REGISTERED]
        rewritten=[n for n,x in registered if x["unchanged"] and x["rewritten_accepted"]]
        generated=[n for n,x in registered if x["tree_equal"]]
        distinct=[k for k in CENSUS if observed("pairs","census",k)]
        rows.append(["rewritten graph accepted and unchanged",len(rewritten),len(registered)," | ".join(rewritten)])
        rows.append(["distinct level and formula",len(distinct),len(CENSUS)," | ".join(distinct)])
        rows.append(["generated tree equals stored tree",len(generated),len(registered)," | ".join(generated)])
    return ["input",*cols],rows

if __name__=="__main__":
    if len(sys.argv)!=2 or sys.argv[1] not in TABLES:
        sys.exit("Choose a table from "+", ".join(TABLES))
    header, rows = data(sys.argv[1])
    target = ROOT / "data" / (sys.argv[1] + ".tsv")
    pending = target.with_suffix(".tmp")
    with pending.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    pending.replace(target)
