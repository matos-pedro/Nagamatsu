import ast,numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
from pathlib import Path
src=ast.parse(Path('/mnt/data/app_nagamatsu_mobile_v7.py').read_text())
for node in src.body:
 if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in ('D2','D5'): globals()[node.targets[0].id]=ast.literal_eval(node.value)
for name,data in [('P2',D2),('P5',D5)]:
 d=np.array([r[:2] for r in data],float); x,y=d[:,0],np.log10(d[:,1]); n=len(x)
 def prep(i,j):
  a,b=x[i],x[j]; t=np.polyfit(np.log10(a),y[i],1); r=y[i]-np.polyval(t,np.log10(a)); s=r.std(); return a,b,(r-r.mean())/s,s,y[j]-np.polyval(t,np.log10(b))-r.mean(),(a[:,None]-a)**2,(b[:,None]-a)**2,t
 folds=[prep(np.setdiff1d(np.arange(n),j),j) for j in np.array_split(np.argsort(x),8)]
 full=prep(np.arange(n),np.arange(n)); grid=np.linspace(x.min(),x.max(),1000)
 def calc(h,fold,cv=False):
  a,l,v=np.exp(h); xx,b,z,s,err,D,E,t=fold; K=a*np.exp(-D/(2*l*l))+(v+1e-10)*np.eye(len(xx)); C=cho_factor(K); w=cho_solve(C,z)
  if cv:
   k=a*np.exp(-E/(2*l*l)); var=np.maximum(a+v-np.sum(k*cho_solve(C,k.T).T,axis=1),1e-15); return (err-s*(k@w))/(s*np.sqrt(var))
  loss=.5*z@w+np.log(np.diag(C[0])).sum()+len(xx)/2*np.log(2*np.pi); delta=grid[:,None]-xx; der=t[0]/(grid*np.log(10))+s*((-delta/l**2)*a*np.exp(-delta**2/(2*l*l)))@w; return loss,der
 def zs(h): return np.concatenate([calc(h,f,True) for f in folds])
 def c(h): return np.sqrt(np.mean(zs(h)**2))
 def cons(h): return np.r_[calc(h,full)[1]-1e-6,c(h)-.95,1.05-c(h)]
 bounds=np.log([[.001,10000],[.1,500],[1e-5,10]])
 starts=[[3,12,.508],[1,2,.1],[100,100,1],[1,5,1],[10,10,2],[.1,1,1],[1,20,2],[10,3,1]]
 base=min([minimize(lambda h:calc(h,full)[0],np.log(s),bounds=bounds,method='SLSQP',constraints=[{'type':'ineq','fun':lambda h:calc(h,full)[1]-1e-6}] if name=='P2' else [],options={'maxiter':150,'ftol':1e-8}) for s in starts[:4]],key=lambda q:q.fun)
 def report(tag,h):
  z=zs(h); print(name,tag,np.exp(h),'LML',-calc(h,full)[0],'c',c(h),'coverage',[(abs(z)<=k).mean() for k in [1,2,3]],'min derivative',calc(h,full)[1].min(),flush=True)
 report('base',base.x)
 best=None
 for s in starts:
  q=minimize(lambda h:calc(h,full)[0],np.log(s),bounds=bounds,method='SLSQP',constraints=[{'type':'ineq','fun':cons}],options={'maxiter':200,'ftol':1e-8})
  if cons(q.x).min()>=-1e-7 and (best is None or q.fun<best.fun): best=q
 if best is not None:
  report('new',best.x); grid=np.linspace(1,40,10001); print('extended derivative',calc(best.x,full)[1].min(),flush=True)
 else: print('no feasible',flush=True)
