"""Inference using the original PyTorch checkpoint format. No remote API."""
from pathlib import Path
import time
from PIL import Image

NAMES=['T-shirt','Pantalon','Pull','Robe','Manteau','Sandale','Chemise','Basket','Sac','Bottine']

class Engine:
    def __init__(self, checkpoint: Path, classifier: Path | None=None):
        import torch
        from src.core import UNet, Diffusion, Evaluator
        self.torch=torch
        self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if self.device.type=='cpu': torch.set_num_threads(min(8,torch.get_num_threads()))
        p=torch.load(checkpoint,map_location='cpu',weights_only=True)
        cfg=p['config']; classes=cfg['class_ids']; width=int(cfg['width']); T=int(cfg['T'])
        if not (1<=len(classes)<=10 and len(set(classes))==len(classes) and all(type(x)==int and 0<=x<10 for x in classes) and width in (8,16,24,32,40,48,64) and 2<=T<=2000):
            raise ValueError('Configuration du checkpoint invalide.')
        self.model=UNet(len(classes),width)
        self.model.load_state_dict(p['model'],strict=True)
        self.model.to(self.device).eval()
        self.diff=Diffusion(T,self.device)
        self.names=[NAMES[i] for i in classes]
        self.cfg=cfg; self.epoch=p.get('epoch'); self.val_loss=p.get('val_loss')
        self.params=sum(p.numel() for p in self.model.parameters())
        self.classifier=None; self.classifier_warning=None
        if classifier is not None and classifier.is_file():
            try:
                net=Evaluator(len(classes)); net.load_state_dict(torch.load(classifier,map_location='cpu',weights_only=True),strict=True)
                self.classifier=net.to(self.device).eval()
            except Exception: self.classifier_warning='CNN optionnel non compatible : score désactivé.'
    def status(self):
        t=self.torch
        return dict(ready=True,device=str(self.device),gpu=t.cuda.get_device_name(0) if self.device.type=='cuda' else 'CPU',classes=self.names,T=self.diff.T,parameters=self.params,epoch=self.epoch,val_loss=self.val_loss,classifier=self.classifier is not None,classifier_warning=self.classifier_warning)
    def sync(self):
        if self.device.type=='cuda': self.torch.cuda.synchronize()
    @staticmethod
    def image(x):
        arr=((x[0,0].detach().float().cpu().clamp(-1,1)+1)*127.5).round().byte().numpy()
        return Image.fromarray(arr)
    def generate(self, *, label, method, steps, guidance, seed, callback):
        t=self.torch
        if label not in self.names: raise ValueError('Classe inconnue.')
        steps=self.diff.T if method=='DDPM' else steps
        if not 1<=steps<=self.diff.T: raise ValueError('Nombre de pas invalide.')
        frames=[]
        def capture(done,total,timestep,x):
            im=self.image(x)
            frames.append((done,timestep,im))
            callback(done,total,timestep,im)
        self.sync()
        if self.device.type=='cuda': t.cuda.reset_peak_memory_stats(self.device)
        start=time.perf_counter()
        x=self.diff.sample(self.model,t.tensor([self.names.index(label)]),method,steps,guidance,seed,callback=capture)
        self.sync(); elapsed=time.perf_counter()-start
        vram=round(t.cuda.max_memory_reserved(self.device)/2**20,2) if self.device.type=='cuda' else None
        predicted=None
        if self.classifier is not None:
            with t.inference_mode():
                probs=self.classifier(x).softmax(1)[0]
                confidence,idx=probs.max(0)
                predicted=dict(label=self.names[int(idx)],confidence=float(confidence),matches=self.names[int(idx)]==label)
        return self.image(x),frames,dict(method=method,steps=steps,guidance=guidance,seed=seed,label=label,seconds=elapsed,device=str(self.device),reserved_MiB=vram,prediction=predicted)
