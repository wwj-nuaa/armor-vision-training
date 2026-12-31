"""Causal tracking for FCN-V2. One instance per video stream."""
from dataclasses import dataclass
from ort_video import V2ORT,cv2,np
from scipy.optimize import linear_sum_assignment

@dataclass
class Track:
    id:int
    color:int
    q:np.ndarray
    velocity:np.ndarray
    scores:np.ndarray
    digit:int
    missed:int=0

def scale(q):
    return max(8.,np.linalg.norm(np.ptp(q,axis=0)))

class Temporal:
    def __init__(self,fps=60):
        self.dt=60/max(1.,fps)
        self.keep=max(1,round(.035*fps))
        self.tracks=[]
        self.next_id=1

    def update(self,items,logits):
        assert len(items)==len(logits)
        qs=[np.asarray(r[1],dtype=float) for r in items]
        predicted=[tr.q+tr.velocity*(tr.missed+1) for tr in self.tracks]
        cost=np.full((len(self.tracks),len(items)),1e5)
        for i,(tr,p) in enumerate(zip(self.tracks,predicted)):
            for j,q in enumerate(qs):
                if tr.color!=items[j][0]:continue
                ratio=scale(q)/scale(p)
                delta=q-p
                dist=np.linalg.norm(delta.mean(0))/scale(p)
                shape=np.linalg.norm(delta-delta.mean(0),axis=1).mean()/scale(p)
                if .52<ratio<1.9 and dist<.57+.05*tr.missed and shape<.38:
                    cost[i,j]=dist+.65*shape+.12*abs(np.log(ratio))+.04*tr.missed
        assigned={j:i for i,j in zip(*linear_sum_assignment(cost)) if cost[i,j]<1e4}
        active=[]
        out=[]
        for j,q in enumerate(qs):
            z=np.asarray(logits[j],dtype=float)
            prob=np.exp(z-z.max())
            prob/=prob.sum()
            evidence=prob*(.25+prob.max())
            if j not in assigned:
                tr=Track(self.next_id,items[j][0],q,np.zeros(2),evidence,int(prob.argmax()))
                self.next_id+=1
            else:
                i=assigned[j]
                tr=self.tracks[i]
                gap=tr.missed+1
                p=predicted[i]
                residual=q-p
                shift=residual.mean(0)
                local=residual-shift
                size=scale(q)
                motion=np.linalg.norm(shift)/size
                change=np.linalg.norm(local,axis=1).mean()/size
                # Alpha-beta translation, with faster correction on large innovations.
                alpha=min(.94,.40+2.6*motion+.15*tr.missed)
                beta=min(.40,.105+motion)
                shape_gain=min(.95,.27+3.1*change+.15*tr.missed)
                filtered=p+alpha*shift+shape_gain*local
                tr.velocity=.94*tr.velocity+beta*shift/gap
                if not cv2.isContourConvex(np.float32(filtered)) or motion>.4:
                    filtered=q
                    tr.velocity[:]=0
                tr.q=filtered
                tr.scores=tr.scores*(.81**(gap*self.dt))+evidence
                winner=int(tr.scores.argmax())
                if tr.scores[winner]-tr.scores[tr.digit]>.085*tr.scores.sum():
                    tr.digit=winner
                tr.missed=0
            active.append(tr)
            out.append([tr.color,tr.q.tolist(),int('1347'[tr.digit]),tr.id,float(tr.scores[tr.digit]/tr.scores.sum())])
        # Keep unmatched tracks only for reassociation. Never output a predicted-only plate.
        for i,tr in enumerate(self.tracks):
            if i not in assigned.values() and tr.missed<self.keep:
                tr.missed+=1
                active.append(tr)
        self.tracks=active
        return out

class CaptureLogits:
    def __init__(self,session):
        self.session=session
        self.values=[]
    def run(self,*args):
        outputs=self.session.run(*args)
        self.values=outputs[0]
        return outputs

class V21(V2ORT):
    def __init__(self,device='cpu',threads=6,fps=60):
        super().__init__(device,threads)
        self.cls=CaptureLogits(self.cls)
        self.reset(fps)
    def reset(self,fps=60):
        self.tracker=Temporal(fps)
    def __call__(self,a,b=None):
        self.cls.values=[]
        det=super().__call__(a)
        return self.tracker.update(det,self.cls.values)
