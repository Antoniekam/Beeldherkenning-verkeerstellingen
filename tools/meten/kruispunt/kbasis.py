from ksporen import *
import collections, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'telling'))
import runcount
KL = {
 'k28a': [('NW',(130,232),(130,300)),('W',(70,300),(70,520)),('ZW',(90,520),(420,610)),('ZO',(930,440),(700,719)),('NO',(430,290),(820,420))],
}
KL['k28b'] = KL['k28c'] = KL['k28d'] = KL['k28a']
KL['k02a']=[('Links',(250,320),(250,420)),('Rechts',(1700,320),(1700,420)),('Onder',(300,760),(1750,760))]
KL['k02b']=KL['k02c']=KL['k02a']
# Rotonde Best, camera 120 (1920x1080): toeloop Zuid vooraan, straat West links, arm Oost rechts.
# Rotonde Heerlen D, camera 4 (1280x720): de noordarm ligt achter de beplanting van het middeneiland en is niet te meten.
KL['hla'] = [('W',(60,250),(60,345)),('Z',(60,640),(1110,640)),('O',(1190,320),(1190,450))]
KL['rbq'] = KL['rbr'] = KL['rbs'] = KL['rbt'] = KL['rbp'] = KL['rbo'] = KL['rbn'] = KL['rbk'] = KL['rbm'] = KL['rbj'] = KL['rbi'] = KL['rbh'] = KL['rbf'] = KL['rbg'] = KL['rba'] = KL['rbb'] = KL['rbc'] = KL['rbd'] = KL['rbe'] = [('W',(504,480),(360,720)),('Z',(396,936),(1800,936)),('O',(1680,516),(1680,672))]
if __name__=='__main__':
    frag=sys.argv[1]
    ev=runcount.count(frag,lines=KL[frag],junction=True,stride=1,keep_beside=True)
    c=collections.Counter(e.stream for e in ev)
    for k,v in sorted(c.items(),key=lambda kv:-kv[1]): print(v,k)
    print(len(ev))
    img=frame(frag,100)
    for n,a,b in KL[frag]: cv2.line(img,a,b,(0,255,255),2); cv2.putText(img,n,a,0,0.7,(0,255,255),2)
    cv2.imwrite(f'{frag}_lines.jpg',img)
