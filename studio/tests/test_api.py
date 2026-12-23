"""Integration checks using an isolated temporary server and a test double."""
import os, tempfile, time, unittest, zipfile, io
from unittest.mock import patch
from pathlib import Path
from PIL import Image
from fastapi.testclient import TestClient

temp=tempfile.TemporaryDirectory()
os.environ['FASTDIFFUSION_STORE']=temp.name
from studio import server

class TestEngine:
    names=['Basket','Sac']
    diff=type('D',(),{'T':200})()
    def status(self):return dict(ready=True,classes=self.names,T=200,device='cpu',gpu='TEST ONLY',parameters=0,classifier=False)
    def generate(self,*,label,method,steps,guidance,seed,callback):
        steps=200 if method=='DDPM' else steps
        im=Image.new('L',(28,28),30); final=Image.new('L',(28,28),170)
        callback(0,steps,200,im);callback(steps,steps,-1,final)
        return final,[(0,200,im),(steps,-1,final)],dict(label=label,method=method,steps=steps,guidance=guidance,seed=seed,seconds=.1 if method=='DDPM' else .02,device='cpu',reserved_MiB=None,prediction=None)

class ApiTest(unittest.TestCase):
    def setUp(self):
        server.engine=None
        self.client=TestClient(server.app)
    def test_no_checkpoint(self):
        self.assertFalse(self.client.get('/api/status').json()['ready'])
        self.assertEqual(self.client.post('/api/generate',json={'label':'Basket'}).status_code,409)
        self.assertEqual(self.client.get('/').status_code,200)
        self.assertEqual(len(self.client.get('/assets/benchmark.json').json()['rows']),7)

    def test_import_archive_without_extracting_arbitrary_paths(self):
        class ImportEngine(TestEngine):
            def __init__(self, checkpoint, classifier):
                assert checkpoint.read_bytes()==b'fixture weights'
                assert classifier.read_bytes()==b'fixture cnn'
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w') as z:
            z.writestr('results/diffusion.pt',b'fixture weights')
            z.writestr('results/classifier.pt',b'fixture cnn')
            z.writestr('../../outside.txt',b'not extracted')
        with patch.object(server,'Engine',ImportEngine):
            response=self.client.post('/api/import',content=buf.getvalue())
        self.assertEqual(response.status_code,200,response.text)
        self.assertTrue(server.engine.status()['ready'])
        self.assertFalse((Path(temp.name)/'outside.txt').exists())
        self.assertEqual((server.MODELS/'diffusion.pt').read_bytes(),b'fixture weights')
    def test_job_and_archive(self):
        server.engine=TestEngine()
        self.assertEqual(self.client.post('/api/generate',json={'label':'Invalid'}).status_code,422)
        self.assertEqual(self.client.post('/api/generate',json={'label':'Basket','guidance':9}).status_code,422)
        req=self.client.post('/api/generate',json={'label':'Basket','steps':25,'compare':True})
        self.assertEqual(req.status_code,200,req.text); jid=req.json()['id']
        for _ in range(100):
            job=self.client.get('/api/jobs/'+jid).json()
            if job['state']!='running':break
            time.sleep(.03)
        self.assertEqual(job['state'],'done',job)
        self.assertEqual([m['steps'] for m in job['record']['outputs']],[200,25])
        self.assertEqual(len(job['record']['frames']),4)
        self.assertEqual(self.client.get('/output/'+jid+'/ddim.png').status_code,200)
        with zipfile.ZipFile(Path(temp.name)/'history'/jid/'generation.zip') as z:
            self.assertIn('metadata.json',z.namelist()); self.assertIn('ddpm.gif',z.namelist())
        self.assertEqual(self.client.get('/api/history').json()[0]['id'],jid)

if __name__=='__main__':unittest.main()
