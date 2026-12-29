from math import cos,ceil,pi,dist,atan2
from cmath import exp
from .vision import letter,scan,present

def play(task):
  goal,items=scan(task,(yield 'top'))
  home=[(-350-106j,0,184,34),(350-106j,0,184,34)]
  if not goal:home[0]=(-224-126j,-pi/2,160,34)
  def cmd(p,t,z,g):return p.real/1000,p.imag/1000,z/1000,t,g/1000
  u=[cmd(*h) for h in home]
  def path(i,*steps):
    for p,t,z,g,*hold in steps:
      a=u[i]
      b=cmd(p,t,z,g)
      n=max(10,ceil(205*dist(a[:3],b[:3])),ceil(38*abs(t-a[3])),*hold)
      for k in range(1,n+1):
        f=.5-.5*cos(pi*k/n)
        u[i]=tuple(x+f*(y-x) for x,y in zip(a,b))
        yield tuple(u)
      for _ in range(4):yield tuple(u)

  if not goal:
    x,t=items[0]
    p=x,(t+pi/4)%(pi/2)-3*pi/4
    b=t%(pi/2)
    q=x,b-pi/2
    yield from path(0,(*p,160,34),(*p,20,34,36),(*p,20,25),(*p,110,25,35))
    yield from path(1,(*q,205,34),(*q,140,34,28),(*q,140,26),(x,b,140,26,70),
                    (x,b,140,34),(x,b,205,34),home[1])
    yield from path(0,(*p,20.6,25,40),(*p,20.6,34),(*p,170,34),home[0])
    return

  x,t=goal
  pen=task=='marker'
  row=task=='jepa'
  order=sorted(range(len(items)),key=lambda j:items[j][0].real)
  for j in range(len(items)):
    i=int(order.index(j)>=2) if row else j
    d,z,w,g,h=(0,88,6,19,195) if pen else (0,33,6,14,195)
    if row:d,z,w,g,h=[14,-14-11.5j,-14-16j,-14+4j][j],11,4,12,114
    y=x+(d+(j-(len(items)-1)/2)*(79 if row else 32))*exp(1j*t)
    def az(p):return atan2((2*i-1)*114-p.real,p.imag+337)
    for _ in range(5):
      p,r=items[j]
      p+=d*exp(1j*r)
      _,a,b=min((max(abs(az(p)-a),abs(az(y)-b))+.02*abs(b-a),a,b)
        for k in range(-2,3) for l in range(-2,3) if (k-l)%2==0
        for a,b in [(r+k*pi,t+l*pi)])
      P=p,a
      Q=y,b
      yield from path(i,(*P,190,g),(*P,z+29,g,35))
      if not row:break
      for _ in range(7):yield tuple(u)
      if present((yield f'wrist{i}'),j):break
      yield from path(i,(*P,170,g),home[i])
      items[j]=letter((yield 'top'),j)
    else:raise ValueError('lost grasp')
    n=max(140,ceil(105*abs(b-a))) if pen else 64
    yield from path(i,(*P,z,g,18),(*P,z,w),(*P,h,w,48),(*Q,h,w,n),(*Q,z+64,w,40),
      (*Q,z+.6,w,36),(*Q,z+.6,g,22 if pen else 10),(*Q,h,g,44),home[i])
  if task=='buds':
    a=1j*exp(1j*t)
    p=x+60*a,t
    q=x-6*a,t
    yield from path(1,(*p,160,6),(*p,72,6),(*q,72,6,44),(*q,170,6),home[1])
