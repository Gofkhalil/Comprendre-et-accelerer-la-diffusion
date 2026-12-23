"""FastAPI local-only server. Jobs use real model, outputs are stored on disk."""
from pathlib import Path
from threading import Lock, Thread
from uuid import uuid4
from datetime import datetime, timezone
import base64, io, json, os, shutil, tempfile, zipfile, time
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict
from typing import Literal

from studio.engine import Engine

ROOT=Path(__file__).resolve().parents[1]
WEB=ROOT/'studio'/'web'
STORE=Path(os.environ.get('FASTDIFFUSION_STORE',ROOT/'studio_data')).resolve()
MODELS=STORE/'models'; HISTORY=STORE/'history'
for p in (MODELS,HISTORY): p.mkdir(parents=True,exist_ok=True)
app=FastAPI(title='FastDiffusion Studio',docs_url=None,redoc_url=None)
app.mount('/assets',StaticFiles(directory=WEB/'assets'),name='assets')
app.mount('/output',StaticFiles(directory=HISTORY),name='output')
app.mount('/static',StaticFiles(directory=WEB),name='static')
lock=Lock(); engine=None; jobs={}; busy=False; load_error=None
MAX_UPLOAD=100*1024**2

def checkpoint_candidates():
    custom=os.environ.get('FASTDIFFUSION_CHECKPOINT')
    return [Path(custom)] if custom else [MODELS/'diffusion.pt',ROOT/'results'/'diffusion.pt',ROOT/'FastDiffusion_run'/'results'/'diffusion.pt',ROOT.parent/'FastDiffusion_run'/'results'/'diffusion.pt',ROOT.parent/'FastDiffusion_AI'/'FastDiffusion_run'/'results'/'diffusion.pt']

def auto_load():
    global engine,load_error
    for path in checkpoint_candidates():
        if path.is_file():
            try: engine=Engine(path,path.with_name('classifier.pt'));load_error=None;return
            except Exception as exc: load_error=str(exc);return
@app.on_event('startup')
def startup(): auto_load()

@app.get('/')
def home(): return FileResponse(WEB/'index.html')
@app.get('/api/status')
def status():
    with lock:
        return {**(engine.status() if engine else dict(ready=False,classes=['T-shirt','Pantalon','Basket','Sac','Bottine'],T=200)), 'busy':busy,'error':load_error}

@app.post('/api/import')
async def import_model(request: Request):
    global engine,busy,load_error
    with lock:
        if busy: raise HTTPException(409,'Une opération est déjà en cours.')
        busy=True
    try:
        with tempfile.TemporaryDirectory(dir=STORE) as tmp:
            folder=Path(tmp); uploaded=folder/'upload'; size=0
            with uploaded.open('wb') as f:
                async for chunk in request.stream():
                    size+=len(chunk)
                    if size>MAX_UPLOAD: raise HTTPException(413,'Limite : 100 Mio.')
                    f.write(chunk)
            # Torch checkpoints are ZIP containers too. Recognize result ZIP only by exact member basename.
            dest=folder/'diffusion.pt'; clf=folder/'classifier.pt'
            if zipfile.is_zipfile(uploaded):
                with zipfile.ZipFile(uploaded) as z:
                    entries={name:[i for i in z.infolist() if not i.is_dir() and Path(i.filename).name==name] for name in ('diffusion.pt','classifier.pt')}
                    if entries['diffusion.pt']:
                        for name,items in entries.items():
                            if not items: continue
                            if len(items)!=1 or items[0].file_size>MAX_UPLOAD: raise ValueError('Archive invalide ou ambiguë.')
                            with z.open(items[0]) as src,(folder/name).open('wb') as dst: shutil.copyfileobj(src,dst)
                    else: shutil.copyfile(uploaded,dest)
            else: shutil.copyfile(uploaded,dest)
            # Validate before replacing an existing model. zip contents are never extracted to arbitrary paths.
            candidate=Engine(dest,clf)
            for name in ('diffusion.pt','classifier.pt'):
                src=folder/name; target=MODELS/name
                if src.exists(): shutil.copyfile(src,target)
                elif target.exists(): target.unlink()
            with lock: engine=candidate;load_error=None
        return status()
    except HTTPException: raise
    except Exception as exc: raise HTTPException(400,f'Import impossible : {exc}')
    finally:
        with lock: busy=False

@app.post('/api/reload')
def reload_model():
    global busy
    with lock:
        if busy: raise HTTPException(409,'Une opération est déjà en cours.')
        busy=True
    try:auto_load()
    finally:
        with lock:busy=False
    return status()

class Generation(BaseModel):
    model_config=ConfigDict(extra='forbid')
    label:str=Field(min_length=1,max_length=40)
    method:Literal['DDPM','DDIM']='DDIM'
    steps:int=Field(default=25,ge=1,le=2000)
    guidance:float=Field(default=3,ge=0,le=5,allow_inf_nan=False)
    seed:int=Field(default=42,ge=0,le=2**32-1)
    compare:bool=False

def run_job(jid,conf,active):
    global busy
    job=jobs[jid]; folder=HISTORY/jid; folder.mkdir()
    try:
        methods=['DDPM','DDIM'] if conf.compare else [conf.method]
        outputs=[]
        for method in methods:
            def capture(done,total,timestep,im):
                name=f'{method.lower()}_frame_{done:04}.png'
                im.save(folder/name)
                with lock:
                    job['progress']=round(100*(len(outputs)+done/total)/len(methods),1)
                    job['phase']=f'{method} • {done}/{total}'
                    job['frames'].append(dict(method=method,step=done,timestep=timestep,url=f'/output/{jid}/{name}'))
            im,frames,meta=active.generate(label=conf.label,method=method,steps=conf.steps,guidance=conf.guidance,seed=conf.seed,callback=capture)
            name=f'{method.lower()}.png'; im.save(folder/name)
            # Genuine captured model states, enlarged with nearest-neighbor for GIF playback.
            gif=f'{method.lower()}.gif'
            up=[f[2].resize((280,280),resample=0) for f in frames]
            up[0].save(folder/gif,save_all=True,append_images=up[1:],duration=250,loop=0)
            meta.update(image=f'/output/{jid}/{name}',gif=f'/output/{jid}/{gif}')
            outputs.append(meta)
        rec=dict(id=jid,created=datetime.now(timezone.utc).isoformat(),outputs=outputs,frames=job['frames'],comparison=conf.compare)
        (folder/'metadata.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding='utf-8')
        with zipfile.ZipFile(folder/'generation.zip','w',zipfile.ZIP_DEFLATED) as z:
            for f in folder.iterdir():
                if f.name!='generation.zip': z.write(f,f.name)
        with lock:job.update(state='done',progress=100,record=rec,phase='Terminé')
    except Exception as exc:
        with lock:job.update(state='error',phase='Échec',error=str(exc))
    finally:
        with lock:busy=False

@app.post('/api/generate')
def generate(conf: Generation):
    global busy
    with lock:
        if engine is None: raise HTTPException(409,'Importez d’abord les poids entraînés.')
        if busy: raise HTTPException(409,'Une génération ou un import est déjà en cours.')
        if conf.label not in engine.names or ((conf.method=='DDIM' or conf.compare) and conf.steps>engine.diff.T): raise HTTPException(422,'Paramètres incompatibles avec le modèle.')
        jid=uuid4().hex; jobs[jid]=dict(id=jid,state='running',progress=0,phase='Initialisation',frames=[])
        busy=True; active=engine
    Thread(target=run_job,args=(jid,conf,active),daemon=True).start()
    return {'id':jid}
@app.get('/api/jobs/{jid}')
def get_job(jid:str):
    with lock:
        if jid not in jobs: raise HTTPException(404,'Génération inconnue.')
        # Serialize a stable copy under lock.
        return json.loads(json.dumps(jobs[jid]))
@app.get('/api/history')
def history():
    records=[]
    for file in HISTORY.glob('*/metadata.json'):
        try: records.append(json.loads(file.read_text(encoding='utf-8')))
        except (OSError,ValueError): pass
    return sorted(records,key=lambda x:x['created'],reverse=True)[:200]
