"""What today's system makes of the kalimba clips: the whistle auto-labeller (peak_tracker,
labelling params) and the live pipeline (humnet-long-gate-ft behind the adaptive gate)."""
import glob, json, sys
from pathlib import Path
import numpy as np, soundfile as sf
from whistle_house.pipeline import Pipeline, PipelineStore, PipelineSpec
pass
S=sys.argv[1]; D=Path('data').resolve()
store=PipelineStore(D/'pipelines')
live=store.get('humnet-long-gate-ft')
lab=PipelineSpec.model_validate({**store.get('hum-log').model_dump(), 'name':'lab','chunk_size':4096,
     'detector':{'name':'peak_tracker','params':{'min_prominence':25.0,'min_duration_s':0.15,'reject_harmonics':True}}})
recs=sorted((json.load(open(j))['created'], j[:-5]) for j in glob.glob(S+'/rec/*.json'))
def ev(e): return f"{e.kind[0]} {e.start:.2f}-{e.end:.2f} {e.median_hz():.0f}Hz"
out={}
for c,p in recs:
    x,sr=sf.read(p+'.wav',dtype='float32')
    res={}
    for nm,spec in (('labeller',lab),('live',live)):
        pl=Pipeline(spec,data_dir=D)
        r=pl.analyze(x)
        res[nm]=[(e.kind,e.start,e.end,e.median_hz()) for e in r.events]
        print(p[-12:],nm.ljust(8),len(r.events),' | '.join(ev(e) for e in r.events))
    out[p[-12:]]=res
json.dump(out,open(S+'/existing.json','w'))
