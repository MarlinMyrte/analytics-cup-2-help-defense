"""Animated GIF for one helper: one court with all defenders, two versions of the helper (his actual path and his best path, each leaving a trail) and the actual threat of each offensive player over time. Usage: HELPER_ID=<player id of the helper> python scripts/make_gifs.py"""

import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src import config
import time, json
from src.court_data import FPS, GAME, game_data
from src.court_plot import draw_court
import numpy as np
from src import help_setup as DH
from src.possession_setup import FLIP, HANDLER, HELPERS, NM, NOT_IN_CELLS, POSS, SCREENER, SHOT_FRAME, SIDE, WINDOW_FRAMES, fr
from src.threat_model import PR50
from src import physical_model as CM2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patches as mp
from matplotlib.lines import Line2D
from PIL import Image

RES=config.RESULTS + '/'; FIG=config.FIGURES + '/'; PID=int(os.environ['HELPER_ID']); assert PID in HELPERS; DEF=NM[PID]; COL=dict(zip(HELPERS,['#e67e22','#8e6bbf','#d9567a','#3a9d8f']))[PID]   # colour of the helper (one per helper, up to four)
R=json.load(open(RES+'regret_%d.json'%PID)); F=R['F']; tt=np.array(F)/FPS; B=np.array([R['best'][str(k)] for k in range(len(F))])

# Position of the best path at any frame, interpolated between its 12 steps. Used for: drawing the best-path marker in every GIF picture.
def bpos(f): return (np.interp(f/FPS,tt,B[:,0]),np.interp(f/FPS,tt,B[:,1]))
gx=np.arange(-46,-1.99,0.5); gy=np.arange(-25,25.01,0.5); GX,GY=np.meshgrid(gx,gy); G=np.stack([GX.ravel(),GY.ravel()],1)
gd=game_data(GAME); short=lambda t:t['teamName'].replace('Lenovo ','')      # team names for the title (the sponsor word is left out)
clk=fr[WINDOW_FRAMES[0]-1]['clock']      # game clock (seconds left in the period) at the pick
TITLE='%s vs %s, %s and %s Pick & Roll, Q%d - %d:%02d left\n%s Best help path vs Actual help path'%(short(gd['homeTeam']),short(gd['awayTeam']),NM[HANDLER],NM[SCREENER],POSS['period'],clk//60,clk%60,DEF)
THREAT_MAX = 1.9      # threat at which the circle colour and size saturate (as drawn before)
GIF_STEP = 2         # frames between the GIF's pictures
GIF_DURATION_MS = 250   # time each picture stays on screen (the pictures are GIF_STEP / FPS = 0.08 s of play apart)
frames=list(range(WINDOW_FRAMES[0],SHOT_FRAME,GIF_STEP))+[SHOT_FRAME]; data=[]; t0=time.time()
for i,f in enumerate(frames):
    sn=DH._orig_snap(fr,f,SIDE,FLIP); a=tuple(map(float,sn['def'][PID]['xy'])); b=bpos(f)
    off={p:list(map(float,o['xy'])) for p,o in sn['off'].items()}; de={p:(np.array(o['xy'],float),np.array(o['v'],float)) for p,o in sn['def'].items()}
    resp=[NM[n] for n,q in off.items() if n not in NOT_IN_CELLS and min(HELPERS,key=lambda h:float(CM2.time_to_reach(de[h][0],de[h][1],q,PR50)))==PID]
    Tm=np.stack([CM2.time_to_reach(*de[h],G,PR50) for h in HELPERS],1); cell=(np.array(HELPERS)[Tm.argmin(1)]==PID).reshape(len(gy),len(gx))
    Ta=DH.threats(f)
    data.append(dict(f=f,a=a,b=tuple(map(float,b)),off={NM[p]:q for p,q in off.items()},de={NM[n]:list(map(float,v[0])) for n,v in de.items() if n!=PID},ball=[float(x) for x in np.array(sn['ball'],float)[:2]] if sn.get('ball') is not None else None,resp=resp,cell=cell,Ta=Ta))
    if i%10==0: print(i,len(frames),'%.0f s'%(time.time()-t0),flush=True)

# Draws one GIF picture: the court, the helper's area shaded, every offensive player with his actual threat, and the two versions of the helper with the trail each has left so far. Used for: every picture of the GIF.
def picture(ax,k):
    d=data[k]; T=d['Ta']; BEST='#2a7fba'; draw_court(ax)
    img=np.zeros(d['cell'].shape+(4,)); img[d['cell'],:3]=matplotlib.colors.to_rgb(COL); img[d['cell'],3]=0.28
    ax.imshow(img,extent=(gx[0]-.25,gx[-1]+.25,gy[-1]+.25,gy[0]-.25),origin='upper',zorder=1,interpolation='nearest',aspect='equal')
    for n,q in d['off'].items():
        v=T.get(n,0); inr=n in d['resp']; r=1.1+1.1*min(v/THREAT_MAX,1)
        ax.add_patch(mp.Circle(q,r,fc=plt.cm.YlOrRd(min(v/THREAT_MAX,1)*.9+.05),ec='#0b0b0b' if inr else '#9a9a9a',lw=2.4 if inr else .6,zorder=3)); ax.text(q[0],q[1]-r-.5,'%s %.2f'%(n,v),ha='center',va='bottom',fontsize=7.5,fontweight='bold' if inr else 'normal',color='#0b0b0b' if inr else '#777777',zorder=5)
    for n,q in d['de'].items(): ax.add_patch(mp.Rectangle((q[0]-1.1,q[1]-1.1),2.2,2.2,fc='#b9b6aa',ec='none',zorder=3)); ax.text(q[0],q[1]+2.6,n,ha='center',va='top',fontsize=6.5,color='#777777',zorder=5)
    for key,col,label in (('a',COL,DEF+' (actual)'),('b',BEST,DEF+' (best path)')):
        xy=np.array([e[key] for e in data[:k+1]]); me=xy[-1]
        ax.plot(xy[:,0],xy[:,1],'-',c=col,lw=2.4,alpha=.85,solid_capstyle='round',zorder=4); ax.plot(*xy[0],'o',c=col,ms=4,zorder=4)
        ax.add_patch(mp.Rectangle((me[0]-1.3,me[1]-1.3),2.6,2.6,fc=col,ec='k',lw=.9,zorder=6)); ax.text(me[0]+(-2 if key=='a' else 2),me[1],label,ha='right' if key=='a' else 'left',va='center',fontsize=7.5,fontweight='bold',color=col,zorder=7)
    if d['ball'] is not None: ax.plot(*d['ball'],'o',c='#eb6834',ms=6,mec='w',zorder=7)
    ax.set_title('%s: %.2f s from the shot (frame %d). Threat in his area (%s): %.2f\nShaded area = Responsibility area (time-to-reach Voronoi)'%(DEF,(SHOT_FRAME-d['f'])/FPS,d['f'],', '.join(d['resp']),sum(T[n] for n in d['resp'])),fontsize=9.5)
# Legend of the GIF, drawn once under every picture.
# Legend of the GIF (two columns), threat colour bar and the definition of the values, drawn once under every picture.
LEGEND=[Line2D([],[],marker='o',ls='',mfc='#fdd27a',mec='#9a9a9a',ms=11,label='Offense'),Line2D([],[],marker='s',ls='',mfc='#b9b6aa',mec='none',ms=11,label='Defense'),Line2D([],[],marker='o',ls='',mfc='none',mec='#0b0b0b',mew=2.4,ms=11,label='Thick ring = Offensive player in the area'),
        Line2D([],[],marker='s',ls='',mfc=COL,mec='k',ms=11,label='Actual help path'),Line2D([],[],marker='s',ls='',mfc='#2a7fba',mec='k',ms=11,label='Best help path')]
imgs=[]
for k in range(len(data)):
    fig,ax=plt.subplots(figsize=(9.6,8.4),dpi=110); picture(ax,k); ax.set_position([.1,.235,.8,.6]); ax.set_anchor('N'); fig.suptitle(TITLE,y=.955,fontsize=11.5,fontweight='bold')
    fig.legend(handles=LEGEND[:3],loc='upper left',bbox_to_anchor=(.2,.105),ncol=1,frameon=False,fontsize=8)
    fig.legend(handles=LEGEND[3:],loc='upper left',bbox_to_anchor=(.5,.105),ncol=1,frameon=False,fontsize=8)
    cb=fig.add_axes([.3,.185,.4,.014]); cb.imshow(plt.cm.YlOrRd(np.linspace(0,1,256)*.9+.05)[None],aspect='auto',extent=(0,THREAT_MAX,0,1)); cb.set_yticks([]); cb.tick_params(labelsize=7.5); cb.set_title('Threat Level Values',fontsize=8.5,pad=3)
    fig.text(.5,.12,'Values = Actual Threat, Actual Threat = P(Pass complete) x Expected Points, based on player options and tendencies',ha='center',fontsize=7.5)
    fig.canvas.draw(); imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3])); plt.close(fig)
imgs[0].save(FIG+'path_%d.gif'%PID,save_all=True,append_images=imgs[1:],duration=GIF_DURATION_MS,loop=0,optimize=True); print('gif done %.0f s'%(time.time()-t0))
