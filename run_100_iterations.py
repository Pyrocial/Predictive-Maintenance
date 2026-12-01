import sys,os,io,contextlib,gc
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'; os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
src=open(sys.argv[1],encoding='utf8').read(); os.chdir(sys.argv[2])
import pandas as pd, tensorflow as tf
code=compile(src,'experiment.py','exec'); fs=[]
for i in range(100):
    g={'__name__':'__main__','display':lambda s:None}
    with contextlib.redirect_stdout(io.StringIO()): exec(code,g)
    fs.append(g['dynamic_df'].assign(Iteration=i+1))
    tf.keras.backend.clear_session(); gc.collect()
    print('iter',i+1,flush=True)
d=pd.concat(fs); d.to_csv(sys.argv[3],index=False)
c=['Recall','Accuracy','Precision','F1-Score']; m=d.groupby('Model')[c].mean(); m.to_csv(sys.argv[4])
print('rows',len(d),'counts',d.groupby('Model').size().unique())
f='{:.2%}'.format
print(m.to_string(float_format=f)); print('STD'); print(d.groupby('Model')[c].std().to_string(float_format=f))
p=d.pivot(index='Iteration',columns='Model',values='Accuracy')
x=p['5. XGBoost Classifier']-p['6. Random Forest Classifier']
print('xgb-rf mean',x.mean(),'sd',x.std(),'wins',(x>0).sum(),'ties',(x==0).sum())
print('ALLDONE')
