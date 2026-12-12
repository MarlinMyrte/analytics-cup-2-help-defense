"""Animated GIF of all helpers of the pick: one court with every defender, each helper drawn twice (his actual path as a solid line and his best path as a dashed line, each leaving a trail) and the actual threat of each offensive player over time. Usage: python scripts/make_gifs.py   (the helpers are the ones with a results/regret_<player id>.json)"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src import config
import time, json
from src.court_data import FPS, GAME, game_data
from src.court_plot import draw_court
import numpy as np
from src import help_setup as DH
from src.possession_setup import FLIP, HANDLER, HELPERS, NM, POSS, SCREENER, SHOT_FRAME, SIDE, WINDOW_FRAMES, fr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patches as mp
from matplotlib.lines import Line2D
from PIL import Image
RES=config.RESULTS + '/'; FIG=config.FIGURES + '/'
COL=dict(zip(HELPERS,['#e67e22','#8e6bbf','#d9567a','#3a9d8f']))      # colour of each helper (one per helper, up to four); his best path has the same colour
H=[h for h in HELPERS if os.path.exists(RES+'regret_%d.json'%h)]; assert H, 'no results/regret_<player id>.json found: run scripts/run_regret.py first'
R={h:json.load(open(RES+'regret_%d.json'%h)) for h in H}; F=R[H[0]]['F']; tt=np.array(F)/FPS; B={h:np.array([R[h]['best'][str(k)] for k in range(len(F))]) for h in H}
# Position of the best path of a helper at any frame, interpolated between its 12 steps. Used for: drawing the best-path marker in every GIF picture.
def bpos(h,f): return (np.interp(f/FPS,tt,B[h][:,0]),np.interp(f/FPS,tt,B[h][:,1]))
gd=game_data(GAME); short=lambda t:t['teamName'].replace('Lenovo ','')      # team names for the title (the sponsor word is left out)
clk=fr[WINDOW_FRAMES[0]-1]['clock']      # game clock (seconds left in the period) at the pick
TITLE='%s vs %s, %s and %s Pick & Roll, Q%d - %d:%02d left\nAll helpers: best help path vs actual help path'%(short(gd['homeTeam']),short(gd['awayTeam']),NM[HANDLER],NM[SCREENER],POSS['period'],clk//60,clk%60)
THREAT_MAX = 1.9      # threat at which the circle colour and size saturate (a display scale, not a model value)
GIF_STEP = 2         # frames between the GIF's pictures
GIF_DURATION_MS = 250   # time each picture stays on screen (the pictures are GIF_STEP / FPS = 0.08 s of play apart)
LEGEND_GAP = .04     # space between the two legend columns (fraction of the figure width)
frames=list(range(WINDOW_FRAMES[0],SHOT_FRAME,GIF_STEP))+[SHOT_FRAME]; data=[]; t0=time.time()
for i,f in enumerate(frames):
    sn=DH._orig_snap(fr,f,SIDE,FLIP)
    data.append(dict(f=f,a={h:tuple(map(float,sn['def'][h]['xy'])) for h in H},b={h:tuple(map(float,bpos(h,f))) for h in H},
        off={NM[p]:list(map(float,o['xy'])) for p,o in sn['off'].items()},de={NM[n]:list(map(float,o['xy'])) for n,o in sn['def'].items() if n not in H},
        ball=[float(x) for x in np.array(sn['ball'],float)[:2]] if sn.get('ball') is not None else None,Ta=DH.threats(f)))
    if i%10==0: print(i,len(frames),'%.0f s'%(time.time()-t0),flush=True)
# Draws one GIF picture: the court, every offensive player with his actual threat, the other defenders, and for each helper his actual path (solid, filled square) and his best path (dashed, hollow square) with the trail each has left so far. Used for: every picture of the GIF.
def picture(ax,k):
    d=data[k]; T=d['Ta']; draw_court(ax)
    for n,q in d['off'].items():
        v=T.get(n,0); r=1.1+1.1*min(v/THREAT_MAX,1)
        ax.add_patch(mp.Circle(q,r,fc=plt.cm.YlOrRd(min(v/THREAT_MAX,1)*.9+.05),ec='#9a9a9a',lw=.6,zorder=3)); ax.text(q[0],q[1]-r-.5,'%s %.2f'%(n,v),ha='center',va='bottom',fontsize=7.5,color='#555555',zorder=5)
    for n,q in d['de'].items(): ax.add_patch(mp.Rectangle((q[0]-1.1,q[1]-1.1),2.2,2.2,fc='#b9b6aa',ec='none',zorder=3)); ax.text(q[0],q[1]+2.6,n,ha='center',va='top',fontsize=6.5,color='#777777',zorder=5)
    for h in H:
        for key,ls in (('a','-'),('b','--')):
            xy=np.array([e[key][h] for e in data[:k+1]]); me=xy[-1]; best=key=='b'
            ax.plot(xy[:,0],xy[:,1],ls,c=COL[h],lw=2.2,alpha=.9,solid_capstyle='round',zorder=4); ax.plot(*xy[0],'o',c=COL[h],ms=4,zorder=4)
            ax.add_patch(mp.Rectangle((me[0]-1.3,me[1]-1.3),2.6,2.6,fc='white' if best else COL[h],ec=COL[h] if best else 'k',lw=1.8 if best else .9,zorder=7 if best else 6))
        a=d['a'][h]; ax.text(a[0]-2,a[1],NM[h],ha='right',va='center',fontsize=7.5,fontweight='bold',color=COL[h],zorder=7)
    if d['ball'] is not None: ax.plot(*d['ball'],'o',c='#eb6834',ms=6,mec='w',zorder=7)
    ax.set_title('%.2f s from the shot (frame %d)'%((SHOT_FRAME-d['f'])/FPS,d['f']),fontsize=9.5)
# Legend of the GIF (two columns), drawn once under every picture; the colour bar of the threat is drawn under the court.
LEG1=[Line2D([],[],marker='o',ls='',mfc='#fdd27a',mec='#9a9a9a',ms=11,label='Offense (colour = actual threat)'),Line2D([],[],marker='s',ls='',mfc='#b9b6aa',mec='none',ms=11,label='Other defense')]
LEG2=[Line2D([],[],marker='s',ls='-',mfc=COL[h],c=COL[h],mec='k',ms=9,label='%s, actual path'%NM[h]) for h in H]+[Line2D([],[],marker='s',ls='--',mfc='white',c='#555555',mec='#555555',ms=9,label='Best help path (dashed, hollow, same colour)')]
imgs=[]
for k in range(len(data)):
    fig,ax=plt.subplots(figsize=(9.6,8.4),dpi=110); picture(ax,k); ax.set_position([.1,.235,.8,.6]); ax.set_anchor('N'); fig.suptitle(TITLE,y=.955,fontsize=11.5,fontweight='bold')
    l1=fig.legend(handles=LEG1,loc='upper left',bbox_to_anchor=(0,.105),frameon=False,fontsize=8); l2=fig.legend(handles=LEG2,loc='upper left',bbox_to_anchor=(0,.105),frameon=False,fontsize=8)
    fig.canvas.draw(); inv=fig.transFigure.inverted(); w1,w2=[inv.transform(l.get_window_extent().max)[0]-inv.transform(l.get_window_extent().min)[0] for l in (l1,l2)]; x1=.5-(w1+LEGEND_GAP+w2)/2      # widths of the two columns: the pair is centred under the court
    l1.set_bbox_to_anchor((x1,.105),transform=fig.transFigure); l2.set_bbox_to_anchor((x1+w1+LEGEND_GAP,.105),transform=fig.transFigure)
    cb=fig.add_axes([.3,.185,.4,.014]); cb.imshow(plt.cm.YlOrRd(np.linspace(0,1,256)*.9+.05)[None],aspect='auto',extent=(0,THREAT_MAX,0,1)); cb.set_yticks([]); cb.tick_params(labelsize=7.5); cb.set_title('Threat Level Values',fontsize=8.5,pad=3)
    fig.canvas.draw(); imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3])); plt.close(fig)
imgs[0].save(FIG+'paths.gif',save_all=True,append_images=imgs[1:],duration=GIF_DURATION_MS,loop=0,optimize=True); print('gif done %.0f s'%(time.time()-t0))
