"""Lancement depuis la racine : python demo/app.py"""
from pathlib import Path
import sys, time
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import torch
import gradio as gr
from PIL import Image
from src.experiment import load_model, NAMES, sync

def build_demo(model,diff,names):
    def generate(label,method,steps,guidance,seed):
        steps=diff.T if method=='DDPM' else min(int(steps),diff.T)
        y=torch.tensor([names.index(label)])
        sync(diff.device); start=time.perf_counter()
        x,trace=diff.sample(model,y,method,steps,float(guidance),int(seed),trace=True)
        sync(diff.device); elapsed=time.perf_counter()-start
        def to_pil(t):
            a=((t[0,0].detach().cpu().clamp(-1,1)+1)*127.5).round().byte().numpy()
            return Image.fromarray(a).resize((224,224),Image.Resampling.NEAREST)
        return to_pil(x),f'{method} | {steps} étapes | {elapsed:.3f} s (avec captures) | seed={int(seed)}',[(to_pil(t), 'Bruit' if i==diff.T else 'Image finale' if i<0 else f't={i}') for i,t in trace]
    with gr.Blocks(title='FastDiffusion AI') as app:
        gr.Markdown('# FastDiffusion AI\n### Du bruit à une image — DDPM vs DDIM\nChoisissez une classe, une méthode et un nombre d’étapes. DDPM utilise toujours toutes les étapes du modèle.')
        with gr.Row():
            with gr.Column():
                label=gr.Dropdown(names,value=names[0],label='Classe'); method=gr.Radio(['DDPM','DDIM'],value='DDIM',label='Méthode'); steps=gr.Slider(1,diff.T,value=min(25,diff.T),step=1,label='Étapes DDIM'); guidance=gr.Slider(0,5,value=3,step=.5,label='Guidance'); seed=gr.Number(value=42,precision=0,label='Graine'); btn=gr.Button('Générer',variant='primary')
            with gr.Column():
                img=gr.Image(label='Image synthétique'); info=gr.Textbox(label='Temps de génération',interactive=False)
        gallery=gr.Gallery(label='Trajectoire de débruitage',columns=5)
        btn.click(generate,[label,method,steps,guidance,seed],[img,info,gallery])
    return app

if __name__=='__main__':
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint=ROOT/'results'/'diffusion.pt'
    if not checkpoint.exists(): raise SystemExit('Entraînez le modèle avec le notebook avant de lancer la démo.')
    cfg=torch.load(checkpoint,map_location='cpu',weights_only=True)['config']
    model,diff=load_model(ROOT/'results',device)
    build_demo(model,diff,[NAMES[i] for i in cfg['class_ids']]).launch()
