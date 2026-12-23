"""Préparation, entraînement, évaluation et export reproductibles."""
import copy, json, time, random, platform, gc, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import FashionMNIST
from torchvision.utils import make_grid
from .core import UNet, Diffusion, Evaluator

NAMES = ['T-shirt','Pantalon','Pull','Robe','Manteau','Sandale','Chemise','Basket','Sac','Bottine']

def save_json(path, obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def setup(cfg,root):
    root=Path(root); out=root/'results'; out.mkdir(parents=True,exist_ok=True)
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cuda':
        torch.cuda.manual_seed_all(cfg['seed']); torch.backends.cudnn.benchmark=False
        total=torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.,11*1024**3/total),0)
    info={'python':platform.python_version(),'torch':str(torch.__version__),'device':str(device),'gpu':torch.cuda.get_device_name(0) if device.type=='cuda' else None,'total_gpu_GiB':round(torch.cuda.get_device_properties(0).total_memory/1024**3,3) if device.type=='cuda' else None,'cuda':torch.version.cuda}
    save_json(out/'environment.json',info); save_json(out/'config.json',cfg)
    print(info)
    if device.type=='cpu': print('ATTENTION : CPU. Activez CUDA pour l’expérience finale.')
    return device,out

def sync(device):
    if device.type=='cuda': torch.cuda.synchronize(device)

def reset_mem(device):
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)

def mem(device):
    return {'allocated_MiB':torch.cuda.max_memory_allocated(device)/2**20,'reserved_MiB':torch.cuda.max_memory_reserved(device)/2**20} if device.type=='cuda' else {'allocated_MiB':None,'reserved_MiB':None}

def clean(device):
    gc.collect()
    if device.type=='cuda': torch.cuda.empty_cache()

def prepare(cfg,root,out,device):
    # Le jeu officiel de test n'est jamais utilisé pour l'entraînement ni la sélection.
    # Miroir HTTPS du dépôt officiel, en secours si le serveur S3 historique échoue.
    FashionMNIST.mirrors = ['https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/', *FashionMNIST.mirrors]
    train=FashionMNIST(str(Path(root)/'data'),train=True,download=True)
    test=FashionMNIST(str(Path(root)/'data'),train=False,download=True)
    rng=torch.Generator().manual_seed(cfg['seed']); classes=cfg['class_ids']
    def make(ds,kind):
        xx=[]; yy=[]
        for new,old in enumerate(classes):
            idx=torch.where(ds.targets==old)[0]; idx=idx[torch.randperm(len(idx),generator=rng)]
            if kind=='train': idx=idx[:cfg['train_per_class']]
            elif kind=='val': idx=idx[cfg['train_per_class']:cfg['train_per_class']+cfg['val_per_class']]
            else: idx=idx[:cfg['test_per_class']]
            xx.append(ds.data[idx,None].float()/127.5-1); yy.append(torch.full((len(idx),),new,dtype=torch.long))
        return TensorDataset(torch.cat(xx),torch.cat(yy))
    # Même permutation pour train et validation => disjoints.
    rng.manual_seed(cfg['seed']); tr=make(train,'train')
    rng.manual_seed(cfg['seed']); va=make(train,'val')
    rng.manual_seed(cfg['seed']+1); te=make(test,'test')
    names=[NAMES[i] for i in classes]
    for ds,num in [(tr,cfg['train_per_class']),(va,cfg['val_per_class']),(te,cfg['test_per_class'])]:
        assert len(ds)==len(classes)*num, 'Sous-ensemble trop grand'
    pd.DataFrame({'class':names,'train':[cfg['train_per_class']]*len(names),'validation':[cfg['val_per_class']]*len(names),'test':[cfg['test_per_class']]*len(names)}).to_csv(out/'dataset.csv',index=False)
    fig,ax=plt.subplots(len(names),5,figsize=(7,len(names)*1.3),squeeze=False)
    for i,name in enumerate(names):
        for j in range(5):
            x=tr.tensors[0][i*cfg['train_per_class']+j,0]
            ax[i,j].imshow(x,cmap='gray',vmin=-1,vmax=1); ax[i,j].axis('off')
            if j==0: ax[i,j].set_title(name,fontsize=9)
    fig.tight_layout(); fig.savefig(out/'01_dataset.png',dpi=150); plt.show(); plt.close(fig)
    def loader(ds,shuffle):
        return DataLoader(ds,batch_size=cfg['batch_size'],shuffle=shuffle,num_workers=0,pin_memory=device.type=='cuda',generator=torch.Generator().manual_seed(cfg['seed']))
    print('Train, validation, test :',len(tr),len(va),len(te),names)
    return tr,va,te,loader(tr,True),loader(va,False),loader(te,False),names

def forward_figure(diff,x,out):
    x=x[None].to(diff.device); g=torch.Generator(device=diff.device).manual_seed(12); noise=torch.randn(x.shape,device=diff.device,generator=g)
    times=[0,diff.T//8,diff.T//4,diff.T//2,3*diff.T//4,diff.T-1]
    fig,axs=plt.subplots(1,len(times)+1,figsize=(12,2))
    for ax,t in zip(axs,[-1]+times):
        z=x if t<0 else diff.noisy(x,torch.tensor([t],device=diff.device),noise)
        ax.imshow(z[0,0].cpu(),cmap='gray',vmin=-1,vmax=1); ax.set_title('Original' if t<0 else f't={t}'); ax.axis('off')
    fig.tight_layout(); fig.savefig(out/'02_diffusion_directe.png',dpi=150); plt.show(); plt.close(fig)

def train_diffusion(cfg,train_loader,val_loader,device,out):
    diff=Diffusion(cfg['T'],device); model=UNet(len(cfg['class_ids']),cfg['width']).to(device)
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr']); amp=device.type=='cuda'
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    best=float('inf'); logs=[]; clean(device); reset_mem(device); sync(device); start=time.perf_counter()
    last=out/'diffusion_last.pt'; bestpath=out/'diffusion.pt'
    # Reprise explicite seulement si la configuration est identique.
    begin=0
    if cfg.get('resume',False) and last.exists():
        p=torch.load(last,map_location=device,weights_only=False)
        assert {k:v for k,v in p['config'].items() if k!='resume'}=={k:v for k,v in cfg.items() if k!='resume'},'Config modifiée'
        model.load_state_dict(p['model']); ema.load_state_dict(p['ema']); opt.load_state_dict(p['optimizer']); scaler.load_state_dict(p['scaler']); begin=p['epoch']; best=p['best']; logs=p['logs']
    for epoch in range(begin,cfg['epochs']):
        model.train(); sums=0; n=0
        for x,y in train_loader:
            x,y=x.to(device),y.to(device); t=torch.randint(diff.T,(len(x),),device=device); eps=torch.randn_like(x)
            y=torch.where(torch.rand(len(y),device=device)<cfg['condition_dropout'],torch.full_like(y,model.n_classes),y)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                loss=nn.functional.mse_loss(model(diff.noisy(x,t,eps),t,y),eps)
            scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(),1.0); scaler.step(opt); scaler.update()
            with torch.no_grad():
                for a,b in zip(ema.parameters(),model.parameters()): a.lerp_(b,1-cfg['ema'])
            sums+=loss.item()*len(x); n+=len(x)
        # Bruit et timesteps fixes pour la comparaison des époques.
        g=torch.Generator(device=device).manual_seed(cfg['seed']+99); total=0; count=0
        with torch.inference_mode():
            for x,y in val_loader:
                x,y=x.to(device),y.to(device); t=torch.randint(diff.T,(len(x),),device=device,generator=g); eps=torch.randn(x.shape,device=device,generator=g)
                loss=nn.functional.mse_loss(ema(diff.noisy(x,t,eps),t,y),eps); total+=loss.item()*len(x); count+=len(x)
        val=total/count; sync(device); rec={'epoch':epoch+1,'train_loss':sums/n,'val_loss':val,'elapsed_s':time.perf_counter()-start,**mem(device)}; logs.append(rec)
        if val<best:
            best=val; torch.save({'config':cfg,'model':ema.state_dict(),'val_loss':best,'epoch':epoch+1},bestpath)
        torch.save({'config':cfg,'model':model.state_dict(),'ema':ema.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'epoch':epoch+1,'best':best,'logs':logs},last)
        pd.DataFrame(logs).to_csv(out/'training.csv',index=False); print(f"Époque {epoch+1:02d}/{cfg['epochs']} | train={sums/n:.4f} | val={val:.4f} | VRAM={rec['reserved_MiB']}")
    frame=pd.DataFrame(logs); fig,ax=plt.subplots(figsize=(7,4)); ax.plot(frame.epoch,frame.train_loss,label='train'); ax.plot(frame.epoch,frame.val_loss,label='validation EMA'); ax.set(xlabel='Époque',ylabel='MSE du bruit'); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out/'03_training.png',dpi=150); plt.show(); plt.close(fig)
    print('Paramètres U-Net :',sum(p.numel() for p in model.parameters())); del model,ema,opt,scaler; clean(device)
    return load_model(out,device)

def load_model(out,device):
    p=torch.load(Path(out)/'diffusion.pt',map_location=device,weights_only=True); cfg=p['config']; m=UNet(len(cfg['class_ids']),cfg['width']).to(device); m.load_state_dict(p['model']); m.eval(); return m,Diffusion(cfg['T'],device)

def train_evaluator(cfg,train_loader,val_loader,test_loader,device,out):
    net=Evaluator(len(cfg['class_ids'])).to(device); opt=torch.optim.AdamW(net.parameters(),lr=.001); best=-1; logs=[]
    @torch.inference_mode()
    def acc(loader):
        net.eval(); n=0; right=0
        for x,y in loader:
            y=y.to(device); p=net(x.to(device)); right+=(p.argmax(1)==y).sum().item(); n+=len(y)
        return right/n
    for epoch in range(cfg['classifier_epochs']):
        net.train(); total=0; n=0
        for x,y in train_loader:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True); loss=nn.functional.cross_entropy(net(x),y); loss.backward(); opt.step(); total+=loss.item()*len(x); n+=len(x)
        score=acc(val_loader); logs.append({'epoch':epoch+1,'loss':total/n,'val_accuracy':score}); print('CNN',epoch+1,score)
        if score>best: best=score; torch.save(net.state_dict(),out/'classifier.pt')
    net.load_state_dict(torch.load(out/'classifier.pt',map_location=device,weights_only=True)); result=acc(test_loader); save_json(out/'classifier_metrics.json',{'validation_accuracy':best,'test_accuracy':result}); pd.DataFrame(logs).to_csv(out/'classifier_training.csv',index=False); print('Accuracy CNN sur images réelles de test :',result)
    return net.eval()

@torch.inference_mode()
def features(net,x,device):
    ps=[]; zs=[]
    for part in x.split(128):
        p,z=net(part.to(device),features=True); ps.append(p.argmax(1).cpu()); zs.append(z.cpu())
    return torch.cat(ps),torch.cat(zs).double()

def feature_distance(a,b):
    # Fréchet sur les embeddings de notre CNN, PAS le FID Inception standard.
    ca=torch.cov(a.T); cb=torch.cov(b.T); eye=torch.eye(a.shape[1],dtype=a.dtype)*1e-6
    ca=ca+eye; cb=cb+eye; v,u=torch.linalg.eigh(ca); s=(u*v.clamp_min(0).sqrt())@u.T
    cross=torch.linalg.eigvalsh(s@cb@s).clamp_min(0).sqrt().sum()
    return max(0.,float((a.mean(0)-b.mean(0)).square().sum()+torch.trace(ca)+torch.trace(cb)-2*cross))

def diversity(z,y,classes):
    # Distance moyenne intra-classe entre embeddings, évite de confondre classe et diversité.
    return float(np.mean([torch.pdist(z[y==i]).mean().item() for i in range(classes)]))

@torch.inference_mode()
def evaluate(cfg,model,diff,net,test_ds,device,out,names):
    k=len(names); count=cfg['generated_per_class']; assert count>=2
    labels=torch.arange(k).repeat_interleave(count)
    # Même nombre de vraies images et de synthétiques par classe.
    xt,yt=test_ds.tensors; assert cfg['test_per_class']>=count
    real_idx=torch.cat([torch.where(yt==i)[0][:count] for i in range(k)])
    pr,zr=features(net,xt[real_idx],device); yr=yt[real_idx]; realdiv=diversity(zr,yr,k)
    # Un seul U-Net, même bruit initial pour chaque configuration et même budget d'images.
    T=diff.T; candidates=[('DDPM',T,1.),('DDIM',T,1.)]+[('DDIM',s,1.) for s in [100,50,25,10] if s<T]+[('DDIM',min(25,T),3.)]
    rows=[]; grids=[]; per_class=[]
    for method,steps,guidance in candidates:
        name=f'{method}_{steps}_g{guidance:g}'; batch=cfg['benchmark_batch']; bench_labels=torch.arange(batch)%k
        clean(device); reset_mem(device)
        # Warm-up propre à la méthode, puis 3 mesures GPU synchronisées.
        diff.sample(model,bench_labels,method,steps,guidance,seed=77); sync(device)
        times=[]; reset_mem(device)
        for r in range(cfg['benchmark_repeats']):
            sync(device); t0=time.perf_counter(); diff.sample(model,bench_labels,method,steps,guidance,seed=100+r); sync(device); times.append(time.perf_counter()-t0)
        memory=mem(device); samples=[]
        for j,y in enumerate(labels.split(cfg['batch_size'])):
            samples.append(diff.sample(model,y,method,steps,guidance,seed=cfg['seed']+500+j).cpu())
        x=torch.cat(samples); pred,z=features(net,x,device)
        fd=feature_distance(zr,z); div=diversity(z,labels,k); accuracy=float((pred==labels).float().mean())
        row={'method':method,'steps':steps,'guidance':guidance,'name':name,'images':len(x),'batch_benchmark':batch,'seconds_per_batch':float(np.median(times)),'std_seconds_batch':float(np.std(times)),'seconds_per_image':float(np.median(times)/batch),'images_per_second':float(batch/np.median(times)),'feature_FD':fd,'class_accuracy':accuracy,'diversity_ratio':div/realdiv if realdiv>0 else float('nan'),**memory}
        rows.append(row); print(row)
        for i,cls in enumerate(names):
            sel=labels==i; re=yr==i; per_class.append({'name':name,'class':cls,'accuracy':float((pred[sel]==i).float().mean()),'feature_FD':feature_distance(zr[re],z[sel]),'diversity_ratio':float(torch.pdist(z[sel]).mean()/torch.pdist(zr[re]).mean().clamp_min(1e-9))})
        # Exemples fixes, même indices et mêmes bruits initiaux entre méthodes.
        idx=torch.cat([torch.where(labels==i)[0][:5] for i in range(k)]); grid=make_grid((x[idx]+1)/2,nrow=5,padding=2,pad_value=.5)[0].numpy(); grids.append((name,grid)); plt.imsave(out/f'{name}.png',grid,cmap='gray',vmin=0,vmax=1)
        pd.DataFrame(rows).to_csv(out/'benchmark_partial.csv',index=False)
    df=pd.DataFrame(rows); df['speedup_vs_DDPM']=df.iloc[0].seconds_per_batch/df.seconds_per_batch
    df.to_csv(out/'benchmark.csv',index=False); pd.DataFrame(per_class).to_csv(out/'benchmark_by_class.csv',index=False)
    fig,axs=plt.subplots(1,len(grids),figsize=(2.6*len(grids),3.5),squeeze=False)
    for ax,(name,grid) in zip(axs[0],grids): ax.imshow(grid,cmap='gray',vmin=0,vmax=1); ax.set_title(name,fontsize=9); ax.axis('off')
    fig.tight_layout(); fig.savefig(out/'04_comparison.png',dpi=160); plt.show(); plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(12,8)); metrics=[('seconds_per_image','Temps (s/image, lot fixe)'),('feature_FD','Distance de Fréchet CNN (plus bas = mieux)'),('class_accuracy','Respect de la classe (proxy CNN)'),('diversity_ratio','Diversité intra-classe (réel = 1)')]
    for ax,(col,title) in zip(axs.flat,metrics):
        ax.bar(df.name,df[col]); ax.set_title(title); ax.tick_params(axis='x',labelrotation=45); ax.grid(axis='y',alpha=.2)
        if col=='diversity_ratio': ax.axhline(1,linestyle='--',color='black')
    fig.tight_layout(); fig.savefig(out/'05_metrics.png',dpi=150); plt.show(); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5)); ax.scatter(df.seconds_per_image,df.feature_FD)
    for _,r in df.iterrows(): ax.annotate(r['name'],(r.seconds_per_image,r.feature_FD),fontsize=8,xytext=(4,3),textcoords='offset points')
    ax.set(xlabel='Secondes par image (lot fixe)',ylabel='Distance de Fréchet CNN',title='Compromis vitesse / qualité'); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out/'06_tradeoff.png',dpi=150); plt.show(); plt.close(fig)
    print(df.to_string(index=False)); return df

def reverse_figure(model,diff,out):
    _,trace=diff.sample(model,torch.tensor([0]),'DDIM',25 if diff.T>=25 else diff.T,3.,seed=123,trace=True)
    fig,axs=plt.subplots(1,len(trace),figsize=(2*len(trace),2),squeeze=False)
    for ax,(t,x) in zip(axs[0],trace): ax.imshow(x[0,0].clamp(-1,1),cmap='gray',vmin=-1,vmax=1); ax.set_title('Bruit' if t==diff.T else 'Final' if t<0 else f't={t}'); ax.axis('off')
    fig.tight_layout(); fig.savefig(out/'07_reverse.png',dpi=150); plt.show(); plt.close(fig)

def export_results(root):
    root=Path(root); out=root/'results'; bundle=root/'FastDiffusion_resultats'
    import zipfile
    with zipfile.ZipFile(str(bundle)+'.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.glob('*')):
            if p.is_file() and p.name not in ('diffusion_last.pt','.gitkeep'): z.write(p,arcname='results/'+p.name)
    print('Archive à transmettre :',str(bundle)+'.zip'); return str(bundle)+'.zip'
