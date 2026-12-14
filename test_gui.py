from streamlit.testing.v1 import AppTest
from pathlib import Path
import sys
sys.path.insert(0,str(Path("pcb_baseline").resolve()))
app=AppTest.from_file("pcb_baseline/app.py",default_timeout=30).run()
def check():
    assert not app.exception and not app.error, app.exception
    return [m.value for m in app.metric]
assert check()[-1]=="100.0%"
app.button[0].click().run()
assert check()==["27.3%","60.0%","37.5%","100.0%","100.0%","100.0%"],check()
app.radio(key="kind").set_value("差異圖").run()
check()
app.selectbox(key="align").select("關閉").run()
assert check()[-1]=="37.5%"
app.selectbox(key="align").select("ECC 平移與旋轉")
app.slider(key="angle").set_value(2.).run()
check()
app.slider(key="T").set_value(80).run()
app.selectbox(key="preset").select("V1 基準").run()
assert app.slider(key="T").value==30
app.button[1].click().run()
assert app.slider(key="dx").value==0 and check()[-1]=="100.0%"
for sample in ["20085299","44000058"]:
    app.selectbox(key="sample").select(sample).run()
    check()
print("GUI PASS")
