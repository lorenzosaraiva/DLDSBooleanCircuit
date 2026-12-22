import json,os,sys
from pathlib import Path
import hashlib
SOURCE_BASE = 'https://github.com/lorenzosaraiva/DLDSBooleanCircuit/blob/main/'


def changed(p,s):
    if not p.exists() or p.read_text()!=s:p.write_text(s)
def generate(dest):
    base=Path(dest);base.mkdir(exist_ok=True,parents=True)
    data=json.loads((base.parent/'thesis-map.json').read_text())
    for i,(title,entries) in enumerate(zip(data['chapters'],data['groups'])):
        leaves=[]
        for j in range(0,len(entries),12):
            part=entries[j:j+12];sub='Part'+str(i)+'_'+str(j//12);leaves.append(sub)
            content=['import Verso','import VersoManual','import VersoBlueprint']+['import '+m for m in sorted({d['module'] for d in part})]+['','open Verso.Genre Verso.Genre.Manual Informal','set_option maxRecDepth 32768','','#doc (Manual) "'+title+' · '+str(1+j//12)+'" =>','']
            for d in part:
                n=d['name'];label='d-'+hashlib.sha256(n.encode()).hexdigest()[:16]
                kind=d['kind']
                path='src/'+d['module'].replace('.','/')+'.lean'
                content += [f':::{kind} "{label}" (lean := "{n}")',
                    (d['number']+' '+d['title']).strip(),'',
                    '`'+n+'`','','```',(' ' if d['statement'].startswith('@') else '')+d['statement'],'```','',
                    'Axioms: '+(', '.join('`'+a+'`' for a in d['axioms']) or 'none')+'.','',
                    '[Lean source]('+SOURCE_BASE+path+'#L'+str(d['line'])+')',':::','']
            changed(base/(sub+'.lean'),'\n'.join(content).rstrip()+'\n')
        head=['import Atlas.'+p for p in leaves]+['','open Verso.Genre Verso.Genre.Manual Informal','set_option maxRecDepth 32768','','#doc (Manual) "'+title+'" =>','']+['{include 0 Atlas.'+p+'}' for p in leaves]
        changed(base/('Chapter'+str(i)+'.lean'),'\n'.join(head)+'\n')
    head=['import Atlas.Chapter'+str(i) for i in range(len(data['chapters']))]+['import VersoBlueprint.Commands.Graph','import VersoBlueprint.Commands.Summary','','open Verso.Genre Verso.Genre.Manual Informal','set_option maxRecDepth 32768','','#doc (Manual) "Deduction graphs" =>','','The definitions and theorems are arranged by thesis chapter. The listings use the short name `Package` in the `DLDS` namespace.','']+['{include 0 Atlas.Chapter'+str(i)+'}' for i in range(len(data['chapters']))]+['','# Summary','','{blueprint_summary}','','# Dependency graph','','{blueprint_graph}']
    changed(base/'Blueprint.lean','\n'.join(head)+'\n')
if __name__=='__main__':generate(sys.argv[1])
