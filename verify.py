"""Run after extracting thucnews-kd.zip. No network, GPU, PyTorch or raw news needed."""
import json,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
E=root/'evidence'
def read(name):
    return json.loads((E/(name+'.json')).read_text(encoding='utf8'))
def check(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-6)
def measure(y,p):
    cm=np.bincount(6*y.astype(int)+p,minlength=36).reshape(6,6)
    return np.array([(p==y).mean(),np.mean(2*cm.diagonal()/(cm.sum(1)+cm.sum(0)))])*100
def scores(y,p):
    return np.array([measure(y,a) for a in p])
def printrow(k,v):
    print(k,'Acc, macro-F1:',np.round(v.mean(0),4))
for line in (root/'SHA256SUMS').read_text(encoding='utf8').splitlines():
    h,f=line.split('  ',1)
    if hashlib.sha256((root/f).read_bytes()).hexdigest()!=h:raise ValueError('Checksum mismatch '+f)
print('Checksums OK')
z=np.load(E/'scores.npz',allow_pickle=False)
seeds=[17,29,43]
def get(fmt,ks=seeds):return np.stack([z[fmt.format(k)] for k in ks])
j=read('song')
print('Tables 4-8')
for arm in ('TW','TF','H','W','F','C','P','K','R'):
    v=scores(z['song_y'],get('song_{}_'+arm))
    check(v,[[j['runs'][str(k)][arm][t] for t in ('accuracy','f1')] for k in seeds])
    printrow(arm,v)
for k in 'KR':print('trigger counts',k,get('mask_{}_'+k).sum((1,2)))
print('Tables 9-10')
for n in (100,1000):
    for k in ('tfidf','teacher','hard','fixed','weighted'):
        v=scores(z['old_y'],get('old_'+str(n)+'_{}_'+k))
        print(n,k,'macro-F1 mean, SD',round(v[:,1].mean(),4),round(v[:,1].std(ddof=1),4))
for k in ('fixed','in_sample','oof','shuffled'):
    v=scores(z['old_y'],get('weight_{}_'+k))
    check(v[:,1],[t['macro_f1']*100 for t in read('oof')['tables']['student_scores'] if t['stat']=='run' and t['method']==k])
    printrow(k,v)
print('Tables 12-13')
for k in ('SS','OS','SO','OO','SO_perm'):
    v=scores(z['explore_y'],get('explore_{}_'+k))
    check(v[:,1],[p['students'][k]['macro_f1_pct'] for p in read('components')['per_seed'].values()])
    printrow(k,v)
print('Tables 14-17')
for panel,y in [('old',z['explore_y']),('new',z['follow_y'])]:
    for name in ('SS','OS','SO','OO','SO_perm'):
        for epoch in ('selected','epoch3','epoch5'):
            ks=seeds+[59,71,83]
            v=scores(y,get('epoch_{}_'+name+'_'+panel+'_'+epoch,ks))
            check(v[:,1],[read('epochs')['panels'][panel]['scores'][str(k)][epoch][name][0] for k in ks])
before=z['epoch_43_SO_new_epoch3']==z['follow_y']
after=z['epoch_43_SO_new_epoch5']==z['follow_y']
check([((~before)&after).sum(),(before&~after).sum()],[227,100])
print('43 / SO before, after:',before.sum(),after.sum())
print('Tables 18-20')
for panel in ('balanced','fresh'):
    y=z[panel+'_y']
    rec=read('sorting')[panel]
    ms={}
    for arm in ('F','repeat','hard','top','soft','TF'):
        ms[arm]=get(panel+'_{}_'+arm).argmax(-1)
    logits=get(panel+'_{}_soft').astype('float64')
    prob=np.exp(logits-logits.max(-1,keepdims=True))
    prob=np.sort(prob/prob.sum(-1,keepdims=True),axis=-1)
    for name,conf in [('soft_gap',prob[:,:,-1]-prob[:,:,-2]),('soft_max',prob[:,:,-1])]:
        rank=np.argsort(conf.reshape(-1,100),axis=1,kind='stable').argsort(axis=1)
        ask=(rank<20).reshape(3,-1)
        ms[name]=np.where(ask,ms['TF'],ms['soft'])
    for arm,p in ms.items():
        v=scores(y,p)
        check(v,rec['scores'][arm])
        printrow(panel+' '+arm,v)
    check(.8*scores(y,ms['soft'])[:,0]+.2*scores(y,ms['TF'])[:,0],np.array(rec['scores']['soft_random'])[:,0])
    m=len(y)//100
    draws=np.random.default_rng(20261221).multinomial(m,[1/m]*m,size=3000)
    acc={k:(v==y).reshape(3,m,100).sum(-1).mean(0) for k,v in ms.items()}
    acc['soft_random']=.8*acc['soft']+.2*acc['TF']
    for pair in ('soft-repeat','soft-hard','soft-top','soft_gap-soft','soft_gap-soft_random','soft_gap-TF'):
        a,b=pair.split('-')
        delta=acc[a]-acc[b]
        ci=np.quantile(draws@delta/m,[.025,.975])
        check(ci,rec['changes'][pair]['CI'][0])
        print(panel,pair,round(delta.mean(),4),np.round(ci,4))
print('PASS: archived prediction checks')

