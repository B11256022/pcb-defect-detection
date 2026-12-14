"""UI test doubles only. No trained weights or performance estimates."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path("pcb_baseline").resolve()))
import detector
from streamlit.testing.v1 import AppTest

def fake(path, modified):
    return None

app=AppTest.from_file("pcb_baseline/app.py",default_timeout=30)
with patch.object(detector,"config",side_effect=FileNotFoundError("test")):
    app.run()
    app.checkbox[0].check().run()
    assert app.warning and not app.exception and app.metric
with patch.object(detector,"config",return_value=("test",1,.25)), patch.object(detector,"load",fake), patch.object(detector,"infer",return_value=[[10,20,30,40,.9,1]]):
    app.run()
    assert not app.exception and len(app.table)==2 and app.table[0].value.iloc[1,1]==1
    app.slider(key="dx").set_value(8).run()
    assert not app.exception and len(app.table)==2
print("Comparison UI PASS (mock)")
