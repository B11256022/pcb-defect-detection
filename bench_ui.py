from streamlit.testing.v1 import AppTest
import sys,time,statistics as s,csv,platform
sys.path.insert(0,'pcb_baseline')
a=AppTest.from_file('pcb_baseline/app.py',default_timeout=60).run()
a.checkbox[0].check().run()
ids=['20085291','20085299','44000058']
vals=[]
with open('ui.csv','w') as f:
 w=csv.writer(f);w.writerow(['image','repeat','ms','platform'])
 for i in range(6):
  for k in ids:
   a.selectbox(key='sample').select(k)
   t=time.perf_counter();a.run();ms=(time.perf_counter()-t)*1000
   assert not a.exception and not a.warning and len(a.table)==2
   if i:w.writerow([k,i,ms,platform.system()]);vals.append(ms)
print(s.mean(vals),s.stdev(vals))
