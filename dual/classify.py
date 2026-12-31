import torch,os,random
from torchvision import datasets,models,transforms as T
from pathlib import Path
torch.set_num_threads(5)
torch.manual_seed(42);random.seed(42)
device='cuda' if torch.cuda.is_available() else 'cpu'
net=models.mobilenet_v3_small()
net.load_state_dict(torch.load('mobile.pth',map_location='cpu',weights_only=True))
net.classifier[-1]=torch.nn.Linear(1024,4)
net.to(device)
loaders=[]
for s in ['train','val','test']:
 aug=[T.RandomAffine(8,translate=(.04,.04),scale=(.92,1.08)),T.ColorJitter(.2,.25)] if s=='train' else []
 ds=datasets.ImageFolder('v1/digits/'+s,T.Compose([T.Grayscale(3),*aug,T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])]))
 print(device,s,ds.classes,len(ds));assert ds.classes==['1','3','4','7']
 loaders.append(torch.utils.data.DataLoader(ds,24,shuffle=s=='train'))
opt=torch.optim.AdamW(net.parameters(),lr=.0005)
def run(loader,train=False):
 net.train(train);hits=0
 with torch.set_grad_enabled(train):
  for x,y in loader:
   x,y=x.to(device),y.to(device);pred=net(x);loss=torch.nn.functional.cross_entropy(pred,y)
   if train:
    opt.zero_grad();loss.backward();opt.step()
   hits+=int((pred.argmax(1)==y).sum())
 return hits/len(loader.dataset)
best=-1
for i in range(20):
 tr=run(loaders[0],True);val=run(loaders[1]);print(i+1,tr,val,flush=True)
 if val>best:
  torch.save(net.state_dict(),'digits_best.pth');best=val
net.load_state_dict(torch.load('digits_best.pth',weights_only=True));print('test',run(loaders[2]))
