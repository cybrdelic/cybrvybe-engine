"""Link the ImGui test to the current Studio objects using the local Ninja build."""
from pathlib import Path
import subprocess as sp,re
root=Path(__file__).resolve().parents[2]
build=root/'build-fast'
raw=sp.check_output(['ninja','-C',str(build),'-t','commands','cybrvybe_engine'],text=True)
commands=[l for l in raw.splitlines() if 'main.cpp.obj' in l]
compile=commands[0].split('/showIncludes')[0]+' /Fodaylight_test.obj /Fdcontrols.pdb /c ../src/editor/check_daylight.cpp'
link=commands[-1].split(' -- ')[-1].split('&&')[0].strip().replace(r'CMakeFiles\cybrvybe_engine.dir\src\main.cpp.obj','daylight_test.obj').replace('cybrvybe_engine.exe','daylight_test.exe').replace('cybrvybe_engine.pdb','daylight_test.pdb')
assert 'daylight_test.exe' in link and 'daylight_test.obj' in link and 'cybrvybe_engine.exe' not in link
for cmd in (compile,link):
 sp.run(cmd,cwd=build,check=True)
sp.run([build/'daylight_test.exe'],cwd=build,check=True,timeout=40)
