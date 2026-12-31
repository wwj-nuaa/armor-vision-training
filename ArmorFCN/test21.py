from temporal21 import Temporal,np
def box(x,c=0):
    return [c,[[x,5],[x+60,5],[x+60,55],[x,55]],1]
def test():
    m=Temporal(60)
    a=[6,0,0,0]
    b=[0,6,0,0]
    out=m.update([box(10),box(190)],[a,b])
    assert [v[3] for v in out]==[1,2]
    out=m.update([box(182),box(18)],[b,a])
    assert [v[3] for v in out]==[2,1]
    for j in range(4):m.update([box(18)],[a])
    assert m.update([box(18)],[b])[0][2]==1
    for _ in range(12):out=m.update([box(18)],[b])
    assert out[0][2]==3
    assert m.update([],[])==[]
    assert m.update([box(18)],[b])[0][3]==1
    assert m.update([box(18,1)],[a])[0][3]!=1
    for _ in range(5):assert not m.update([],[])
    assert m.update([box(18)],[a])[0][3]!=1
    m=Temporal(120)
    for j in range(100):
        q=m.update([box(5*j)],[a])[0][1]
    assert abs(q[0][0]-495)<3
    print('association, color, fusion, recovery, expiry, motion tests passed')
if __name__=='__main__':test()
