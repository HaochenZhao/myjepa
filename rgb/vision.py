from cmath import phase,exp,pi
import numpy as np
from .calibration import W,H,F,Y,Z

# Complex XY in mm. Crop after a coarse colour search.
def points(im,i,z):
  def find(a):
    r,g,b=a.transpose(2,0,1)
    return np.nonzero(((r<70)&(g>106)&(b>180),(r<60)&(g>145)&(b>92)&(b<135),
      (r>175)&(g<78)&(b<80),(r>202)&(g>166)&(b<54),(r>165)&(g<78)&(b>145),
      (r<59)&(g>160)&(b<92),(r>177)|(g>159)|(b>188))[i])
  y,x=find(im[::5,::5])
  if len(x)<3:raise ValueError('missing RGB')
  l,t=max(0,x.min()*5-10),max(0,y.min()*5-10)
  y,x=find(im[t:y.max()*5+11,l:x.max()*5+11])
  return (x+l+.5-W/2+1j*(H/2-y-t-.5))*((Z-z)/F)+1j*Y

def letter(im,i):
  p=points(im,i,22)
  c,m,n=[(4.448-1.74j,-241.29+61.79j,690-2718j),(-3.566,-232.91,-2068),
    (-3.169+6.115j,-89.87+142.18j,4002+2296j),(1.183j,-130.57,-575j)][i]
  u=p-p.mean()
  a=phase((u**2).mean()/m)/2
  if ((u**3).mean()*exp(-3j*a)/n).real<0:a+=pi
  return p.mean()-c*exp(1j*a),(a+pi)%(2*pi)-pi

def scan(task,im):
  if task=='cube':
    p=points(im,6,60)
    return None,[(p.mean(),phase(-((p-p.mean())**4).mean())/4)]
  z,y={'jepa':(0,40),'marker':(54,-16),'buds':(24,-13)}[task]
  p=points(im,4,z)
  a=phase(((p-p.mean())**2).mean())/2
  v=exp(1j*a)
  u=p/v
  goal=v*((u.real.min()+u.real.max())/2+1j*(u.imag.mean()-y)),a
  if not z:return goal,[letter(im,i) for i in range(4)]
  z=144 if z==54 else 42
  yellow=points(im,3,z)
  items=[]
  for k in ([2] if z==144 else [2,5]):
    x=points(im,k,z).mean()
    near=yellow[abs(yellow-x)<15]
    if not len(near):raise ValueError('cap')
    b=near.mean()
    items.append(((x+b)/2,phase(b-x)))
  return goal,items

def present(im,i):
  y=np.linspace(-1,1,17)*(11 if i else 26)-64
  v=72-122*(-.888*y-46.46)/(89.688-.46*y)
  r,g,b=im[v.astype(int),94:98].astype(float).transpose(2,0,1)
  return [(b>1.3*g)&(g>1.6*r),(g>1.25*b)&(b>1.6*r),
    (r>2*g)&(r>2*b),(r>1.12*g)&(g>2*b)][i].mean()>.85
