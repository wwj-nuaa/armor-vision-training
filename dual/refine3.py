from prep import *
import torch,random
from torchvision import models,transforms as T,datasets
from PIL import Image
torch.set_num_threads(4);torch.manual_seed(124);random.seed(124)
class Light:
 def __call__(self,img):
  a=np.array(img,dtype=np.float32)
  u=random.random()
  if u<.32:a=a*random.uniform(.32,.65)+np.random.normal(0,random.uniform(6,18),a.shape)
  elif u<.64:
   y,x=np.ogrid[:96,:96];a+=random.uniform(65,190)*np.exp(-((x-random.uniform(-40,136))**2+(y-random.uniform(0,96))**2)/(2*random.uniform(60,200)**2))[:,:,None]
  elif u<.85:a*=random.uniform(.45,1.65)
  return Image.fromarray(a.clip(0,255).astype('uint8'))
def loader(s):
 aug=[T.RandomAffine(6,translate=(.04,.04))] if s=='train' else []
 ds=datasets.ImageFolder('v1/digits/'+s,T.Compose([Light(),T.Grayscale(3),*aug,T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])]))
 return torch.utils.data.DataLoader(ds,24,shuffle=s=='train')
net=models.mobilenet_v3_small(num_classes=4)
net.load_state_dict(torch.load('v2/digits.pth',map_location='cpu',weights_only=True))
net.cuda()
print(torch.cuda.get_device_name(),flush=True)
opt=torch.optim.AdamW(net.parameters(),lr=.000024)
tr=loader('train');va=loader('val')
best=351
for i in range(10):
 for train in [True,False]:
  net.train(train);hits=n=0
  for layer in net.modules():
   if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()
  np.random.seed(124+i if train else 77);random.seed(124+i if train else 77)
  with torch.set_grad_enabled(train):
   for _ in range(1 if train else 3):
    for x,y in (tr if train else va):
     x=x.cuda();y=y.cuda()
     z=net(x)
     if train:
      opt.zero_grad()
      u=net(x+torch.randn_like(x)*.10)
      ce=torch.nn.functional.cross_entropy
      loss=(ce(z,y)+ce(u,y))*.5+.4*(z.softmax(1)-u.softmax(1)).square().sum(1).mean()
      loss.backward();opt.step()
     hits+=int((z.argmax(1)==y).sum());n+=len(y)
  print(i+1,train,hits/n,flush=True)
  if not train and hits>best:
   best=hits;torch.save(net.state_dict(),'v3/digits.pth')

