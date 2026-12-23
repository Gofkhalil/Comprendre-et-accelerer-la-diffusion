"""U-Net conditionnel compact et échantillonneurs DDPM/DDIM, PyTorch pur."""
import math
import torch
from torch import nn
import torch.nn.functional as F

class TimeEmbedding(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.dim = dim
    def forward(self, t):
        f = torch.exp(-math.log(10000) * torch.arange(self.dim//2, device=t.device) / (self.dim//2-1))
        a = t.float()[:, None] * f[None, :]
        return torch.cat((a.sin(), a.cos()), dim=1)

class Block(nn.Module):
    def __init__(self, cin, cout, emb=128):
        super().__init__()
        self.a = nn.Conv2d(cin, cout, 3, padding=1)
        self.n1 = nn.GroupNorm(8, cout)
        self.b = nn.Conv2d(cout, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(8, cout)
        self.e = nn.Linear(emb, cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
    def forward(self, x, e):
        h = F.silu(self.n1(self.a(x))) + self.e(F.silu(e))[:, :, None, None]
        h = self.n2(self.b(F.silu(h)))
        return F.silu(h + self.skip(x))

class UNet(nn.Module):
    def __init__(self, n_classes=5, width=32):
        super().__init__()
        self.n_classes = n_classes
        self.time = nn.Sequential(TimeEmbedding(), nn.Linear(64,128), nn.SiLU(), nn.Linear(128,128))
        self.label = nn.Embedding(n_classes+1,128) # dernière classe = condition absente
        self.b1 = Block(1,width)
        self.d1 = nn.Conv2d(width,width*2,4,2,1)
        self.b2 = Block(width*2,width*2)
        self.d2 = nn.Conv2d(width*2,width*3,4,2,1)
        self.mid = nn.ModuleList([Block(width*3,width*3), Block(width*3,width*3)])
        self.u2 = nn.ConvTranspose2d(width*3,width*2,4,2,1)
        self.b3 = Block(width*4,width*2)
        self.u1 = nn.ConvTranspose2d(width*2,width,4,2,1)
        self.b4 = Block(width*2,width)
        self.out = nn.Conv2d(width,1,3,padding=1)
    def forward(self,x,t,y):
        e = self.time(t) + self.label(y)
        a = self.b1(x,e); b = self.b2(self.d1(a),e)
        h = self.d2(b)
        for block in self.mid: h = block(h,e)
        h = self.b3(torch.cat([self.u2(h),b],1),e)
        h = self.b4(torch.cat([self.u1(h),a],1),e)
        return self.out(h)

class Diffusion:
    def __init__(self,T,device):
        self.T = T
        self.device = torch.device(device)
        t = torch.linspace(0,1,T+1,device=device,dtype=torch.float64)
        a = torch.cos((t+0.008)/1.008*math.pi/2).square(); a = a/a[0]
        self.beta = (1-a[1:]/a[:-1]).clamp(1e-5,0.999).float()
        self.alpha = 1-self.beta
        self.abar = self.alpha.cumprod(0)
    def noisy(self,x,t,noise):
        a = self.abar[t].view(-1,1,1,1)
        return a.sqrt()*x+(1-a).sqrt()*noise
    @torch.inference_mode()
    def sample(self,model,labels,method='DDIM',steps=25,guidance=1.,seed=42,trace=False,callback=None):
        method = method.upper()
        if method not in ('DDPM','DDIM'): raise ValueError('Méthode inconnue')
        if not 1 <= steps <= self.T: raise ValueError('Nombre d’étapes invalide')
        if method=='DDPM' and steps!=self.T: raise ValueError('DDPM de référence : T étapes obligatoires')
        if guidance < 0: raise ValueError('Guidance négative')
        model.eval(); labels = labels.to(self.device,dtype=torch.long)
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        x = torch.randn((len(labels),1,28,28),device=self.device,generator=gen)
        ts = torch.linspace(self.T-1,0,steps).round().long().tolist()
        snapshots = [(self.T,x[:1].detach().cpu())] if trace else []
        if callback is not None: callback(0, steps, self.T, x[:1].detach().cpu())
        null = torch.full_like(labels,model.n_classes)
        for i,k in enumerate(ts):
            t = torch.full_like(labels,k)
            if guidance==1:
                eps = model(x,t,labels)
            else:
                uncond,cond = model(torch.cat([x,x]),torch.cat([t,t]),torch.cat([null,labels])).chunk(2)
                eps = uncond+guidance*(cond-uncond)
            a = self.abar[k]
            prev = ts[i+1] if i+1<len(ts) else -1
            ap = self.abar[prev] if prev>=0 else torch.ones((),device=self.device)
            x0 = ((x-(1-a).sqrt()*eps)/a.sqrt()).clamp(-1,1)
            # Recalcul de epsilon après clipping pour garder la cohérence DDIM.
            if method=='DDIM':
                eps = (x-a.sqrt()*x0)/(1-a).sqrt()
                x = ap.sqrt()*x0+(1-ap).sqrt()*eps
            else:
                beta = self.beta[k]; alpha = self.alpha[k]
                mean = ap.sqrt()*beta/(1-a)*x0 + alpha.sqrt()*(1-ap)/(1-a)*x
                var = beta*(1-ap)/(1-a)
                x = mean + var.clamp_min(0).sqrt()*torch.randn(x.shape,device=self.device,generator=gen) if k>0 else mean
            capture = i==0 or (i+1)%max(1,steps//10)==0 or i==steps-1
            if capture and (trace or callback is not None):
                frame = x[:1].detach().cpu()
                if trace: snapshots.append((prev,frame))
                if callback is not None: callback(i+1,steps,prev,frame)
        x = x.clamp(-1,1)
        return (x,snapshots) if trace else x

class Evaluator(nn.Module):
    """CNN indépendant, entraîné exclusivement sur des images réelles."""
    def __init__(self,n_classes):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(1,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2))
        self.feature = nn.Sequential(nn.Flatten(),nn.Linear(64*7*7,64),nn.ReLU())
        self.head = nn.Linear(64,n_classes)
    def forward(self,x,features=False):
        z = self.feature(self.conv(x)); p = self.head(z)
        return (p,z) if features else p
