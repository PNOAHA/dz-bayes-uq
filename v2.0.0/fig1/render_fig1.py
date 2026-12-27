"""Render Figure 1, a regional relief map and two site details, offline.

All sample positions use the archived coordinate table. Page geometry
is in points measured from the upper left.
"""
import shutil
import sys, argparse, csv, json, subprocess
from pathlib import Path
from itertools import combinations
if not __debug__:
    raise RuntimeError("Use python -B without -O")
sys.dont_write_bytecode=True
from local_cache import ROOT, DATA, cache_argument
from describe_inputs import sha, verify
import matplotlib as mpl
mpl.use('Agg')
import numpy as np
from matplotlib import pyplot as plt,patheffects as pe
from matplotlib.patches import Polygon,Rectangle,FancyArrowPatch,PathPatch
from matplotlib.path import Path as MP
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from PIL import Image
import PIL, scipy, contourpy
import terrain as geo

STEM='Fig1_study_area_samples'
INK='#162E40'
SLATE='#445F71'
FAULT='#211E22'
BLUE='#154D97'
PURPLE='#633986'
LILAC='#b595d9'
MAGENTA='#CC79A7'
CHARCOAL='#43474A'
WHITE='#ffffff'
W=516
H=532
TOP=15
K=470/geo.W
BOTTOM=TOP+geo.H*K
PAPER=(W/72,H/72)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'text.color':INK,
    'pdf.fonttype':42,'pdf.compression':7,'path.simplify':False,
    'lines.solid_capstyle':'round','figure.dpi':144,'savefig.facecolor':'white',
    'text.hinting':'none','image.composite_image':False})
def read(name):return json.loads((DATA/name).read_bytes())
def sources(cache):
    inputs=verify(cache)
    with (DATA/'Fig1_study_area_samples.csv').open(encoding='utf-8') as f:
        rows=[dict(sample=r['sample'],lon=float(r['lon']),lat=float(r['lat']),
                   basin=r['basin'],site=int(r['site']),n=int(r['n'])) for r in csv.DictReader(f)]
    sites={r['site']:(r['lon'],r['lat']) for r in rows}
    assert len(set(r['sample'] for r in rows))==15
    assert all((r['basin']=='NCC_north_margin')==(r['site']<=2) for r in rows)
    assert all(sites[r['site']]==(r['lon'],r['lat']) for r in rows)
    assert len(rows)==15 and len(set(sites.values()))==len(sites)==11
    assert sum(r['basin']=='Songliao' for r in rows)==11
    return inputs,rows,sites,read('frozen_geometry.json')

def M(lon,lat):
    x,y=geo.forward(lon,lat)
    return np.array([W/2+K*x,TOP+K*(geo.Y1-y)])
def P(points):
    return M(*np.array(points).T).T
def unmap(points):
    x,y=np.asarray(points).T
    return np.stack(geo.inverse((x-W/2)/K,geo.Y1-(y-TOP)/K),axis=-1)
def stroke(w,alpha=1):
    return [pe.Stroke(linewidth=w,foreground=to_rgba(WHITE,alpha),joinstyle='round'),pe.Normal()]
def offset(angle):
    r=np.radians(angle)
    return np.array([np.cos(r),-np.sin(r)])
def new_page():
    global fig,ax,texts,marker_log
    fig=plt.figure(figsize=PAPER)
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,W),ylim=(H,0),aspect='equal')
    ax.axis('off')
    texts=[]
    marker_log={}
def line(points,color=INK,lw=.65,z=10,ls='-',halo=0,alpha=1):
    ln,=ax.plot(*np.asarray(points).T,color=color,lw=lw,ls=ls,zorder=z,alpha=alpha)
    if halo: ln.set_path_effects(stroke(halo,.88))
    return ln
def poly(p,fc,ec='none',lw=.5,z=10):
    obj=Polygon(p,fc=fc,ec=ec,lw=lw,zorder=z,joinstyle='round')
    return ax.add_patch(obj)
def label(p,s,size=8,*,bold=False,it=False,c=INK,ang=0,ha='center',halo=0,z=32):
    style=dict(fontsize=size,weight='bold' if bold else 'normal',style='italic' if it else 'normal',
               va='center',ha=ha,rotation=ang,rotation_mode='anchor',linespacing=1.13)
    if halo:
        # Separate outline from live TrueType text in the vector PDF.
        shadow=ax.text(*p,s,color=WHITE,zorder=z-.1,**style)
        shadow.set_path_effects([pe.Stroke(linewidth=halo,foreground=to_rgba(WHITE,.84),joinstyle='round')])
    obj=ax.text(*p,s,color=c,zorder=z,**style)
    texts.append(obj)
    return obj
def mark(p,square=False,size=6.3,z=25):
    m='s' if square else 'o'
    ax.plot(*p,ls='none',marker=m,ms=size+1.8,mew=.5,mec=WHITE,mfc=WHITE,zorder=z)
    artist,=ax.plot(*p,ls='none',marker=m,ms=size,mew=.85,mec='#171825',
        mfc=MAGENTA if square else CHARCOAL,zorder=z+.5)
    return artist
def arrow(a,b,plate=False,legend=False):
    options=dict(arrowstyle='-|>',mutation_scale=(15 if legend else 18) if plate else (7.8 if legend else 9.3),
                 lw=(2 if legend else 2.55) if plate else 1.05,shrinkA=0,shrinkB=0,
                 color=BLUE if plate else FAULT,zorder=17,joinstyle='round',capstyle='round')
    ar=ax.add_patch(FancyArrowPatch(a,b,**options))
    if not legend: ar.set_path_effects(stroke(options['lw']+1.75,.95))
    return ar

def relief(raster,contours,cache):
    border=np.column_stack([W/2+K*geo.BORDER[:,0],TOP+K*(geo.Y1-geo.BORDER[:,1])])
    frame=poly(border,'none',INK,.8,31)
    im=ax.imshow(raster,extent=[23,493,BOTTOM,TOP],origin='upper',interpolation='none',zorder=0)
    im.set_clip_path(frame)
    # Restrict coastal strokes to the marine part of the domain. Inland lakes
    # use Natural Earth shoreline rings, including islands and peninsulas.
    lines=[P(a) for a in contours if len(a)>8 and a[:,0].min()>115]
    lc=LineCollection(lines,colors='#487485',linewidths=.35,zorder=2,alpha=.88)
    ax.add_collection(lc).set_clip_path(frame)
    rings=[MP(P(r),closed=True) for r in geo.features('lakes',cache)]
    lake=PathPatch(MP.make_compound_path(*rings),fc='#b9dce9',ec='#568799',lw=.35,zorder=2)
    ax.add_patch(lake).set_clip_path(frame)
    for lon in range(105,136,5):
        p=M(lon,38)
        if lon not in [105,135]:
            line([p,M(lon,55)],SLATE,.4,3,(0,(3,4)),alpha=.43)
        d=offset(geo.N*(lon-120)-90)
        line([p,p+3*d],INK,.65,31)
        label(p+11*d,f'{lon}°E',8.1)
    for lat in [40,45,50,55]:
        if lat<55:
            lon=np.linspace(105,135,301)
            line(M(lon,lat).T,SLATE,.4,3,(0,(3,4)),alpha=.43)
        for side in (-1,1):
            p=M(120+side*15,lat)
            d=side*offset(geo.N*side*15)
            line([p,p+3*d],INK,.65,31)
            if side<0:
                label(p+6*d,f'{lat}°N',8.1,ha='right')
    # Local true north parallel to the western meridian.
    p=np.array([37.,54.])
    d=offset(90-15*geo.N)
    e=offset(-15*geo.N)
    pts=np.array([p+12*d,p-10*d-4.7*e,p-6*d,p-10*d+4.7*e])
    poly(pts,WHITE,INK,.85,22)
    poly(pts[:3],INK,INK,.65,23)
    label(p+20*d,'N',9,bold=True)
    # Conformal scale is isotropic. The bar is centred at standard parallel 40 N.
    mid=M(108.55,40)
    v=offset(0)
    n=offset(90)
    p=mid-200*K*v
    for i in range(2):
        a=p+i*200*K*v
        b=a+200*K*v
        poly([a,b,b+3.2*n,a+3.2*n],INK if i==0 else WHITE,INK,.65,23)
    for i,s in enumerate(['0','200','400 km']):
        label(p+i*200*K*v-7.1*n,s,7.7,halo=2.1)

def map_arrows(frozen):
    # Direction labels describe motion, not the wall. Reverse each arrow in
    # place, retaining both endpoints and the original drawing order.
    assert set(frozen)=={'Tanlu NE','Tanlu SW','Palaeo-Pacific'}
    def reverse(a):
        return dict(start=a['end'],end=a['start'])
    return {'Tanlu SW':reverse(frozen['Tanlu NE']),
            'Tanlu NE':reverse(frozen['Tanlu SW']),
            'Palaeo-Pacific':frozen['Palaeo-Pacific']}

def check_kinematics(frozen,audit,icon):
    # Recover the wall independently of the arrow labels. At the midpoint
    # latitude, the NW wall lies west of the local NE-striking trace.
    trace=unmap(audit['Tanlu']['page_xy_pt'])
    assert np.all(np.diff(trace[:,1])>0)
    walls={}
    for wall,key,source,sign in [('NW','Tanlu SW','Tanlu NE',-1),
                                  ('SE','Tanlu NE','Tanlu SW',1)]:
        pair=unmap(audit[key]['page_xy_pt'])
        original=frozen[source]
        expected=np.array([original['end'],original['start']])
        assert np.max(np.abs(pair-expected))<1e-10
        lon,lat=pair.mean(axis=0)
        delta=lon-np.interp(lat,trace[:,1],trace[:,0])
        assert sign*delta>0 and np.all(sign*(pair[1]-pair[0])>0)
        walls[wall]=dict(frozen_key=source,map_key=key,
                         midpoint_minus_trace_longitude_deg=float(delta))
    plate=frozen['Palaeo-Pacific']
    assert np.max(np.abs(unmap(audit['Palaeo-Pacific']['page_xy_pt'])-
                         [plate['start'],plate['end']]))<1e-10
    upper,lower=(np.asarray(a._posA_posB) for a in icon)
    assert upper[0,1]==upper[1,1]<lower[0,1]==lower[1,1]  # y increases downwards
    assert upper[1,0]<upper[0,0] and lower[1,0]>lower[0,0]
    assert sum(isinstance(a,FancyArrowPatch) for a in ax.patches)==6
    return dict(frozen_arrows_lon_lat=frozen,wall_checks=walls,
                legend_page_xy_pt=dict(upper=upper.tolist(),lower=lower.tolist()),
                map_arrows=3,legend_arrows=3)

def overlays(g):
    audit={}
    def record(name,ref,points):
        err=np.max(np.abs(unmap(points)-ref))
        assert err<1e-10
        audit[name]={'vertices':len(ref),'max_inverse_error_deg':float(err),
                     'page_xy_pt':np.asarray(points).tolist()}
    for key,b in g['basins'].items():
        verts=b['vertices']
        a=poly(P(verts),to_rgba(LILAC,.64),PURPLE,.89,5)
        record(key,verts,a.get_xy()[:-1])
    for key,b in g['structures'].items():
        verts=b['vertices']
        pts=P(verts)
        ls='-'
        if b['certainty']=='approximate':
            # Preserve the 6:3 dash pattern and end on a complete dash.
            length=np.linalg.norm(np.diff(pts,axis=0),axis=1).sum()
            cycles=round(length/(1.38*9)-2/3)
            unit=length/((cycles*9+6)*1.38)
            ls=(0,(6*unit,3*unit))
        a=line(pts,FAULT,1.38,11,ls,halo=2.6)
        record(key,verts,a.get_xydata())
    for key,verts in g['thrusts'].items():
        a=poly(P(verts),FAULT,FAULT,.4,13)
        record(key+' barb',verts,a.get_xy()[:-1])
    for key,arr in g['arrows'].items():
        points=np.array([arr['start'],arr['end']])
        a=arrow(*P(points),plate=key=='Palaeo-Pacific')
        record(key,points,a._posA_posB)
    return audit
def names():
    for x,y,s in [(119.8,54.15,'Siberian Craton'),(111.2,47.9,'CAOB'),(112.64,39.02,'North China Craton')]:
        label(M(x,y),s,10.9,bold=True,halo=2.55)
    for x,y,s,ang in [(119.55,49.31,'Hailar',0),(113.8,44.18,'Erlian',10),
                      (125.67,47.5,'Songliao',0)]:
        label(M(x,y),s,8.3,bold=True,c='#382350',halo=1.65,ang=ang)
    for x,y,s,ang in [(119.55,52.19,'Mongol–Okhotsk Suture',0),
                      (110.,41.83,'Solonker Suture',-5),(130.85,48.25,'Tanlu Fault Zone',69)]:
        label(M(x,y),s,8.7,it=True,c=FAULT,halo=2.25,ang=ang)
    label(M(132.28,40.56),'Palaeo-Pacific\nsubduction',8.5,bold=True,c=BLUE,halo=1.8)
    for x,y,s,ang in [(123.34,49.44,'Greater Hinggan Range',61),(117.56,40.53,'Yanshan Belt',9),
                      (126.22,40.54,'Korean\nPeninsula',0)]:
        label(M(x,y),s,8.0,it=True,c='#3f4939',halo=2.0,ang=ang)
    for x,y,s,ang in [(119.58,38.77,'Bohai Sea',5),(132.56,39.17,'Sea of Japan',0)]:
        label(M(x,y),s,8.35,c='#194660',it=True,halo=1.5,ang=ang)

def samples(sites):
    # Only labels and unheaded leaders use offsets. Each actual marker is
    # drawn on its own source pair. The three closest circles overlap in (a,b).
    positions={s:M(*pt) for s,pt in sites.items()}
    layout={1:(-10,'05FW007/8'),2:(-10,'100821-1/3'),
            7:(-7,'S12518/9'),8:(-1,'S12650/1'),9:(-7,'S12652'),
            10:(-5,'S12653'),11:(9,'S12654'),6:(5.5,'SL0929–32 (b)')}
    for i,(dy,name) in layout.items():
        p=positions[i]
        ha='left' if i==1 else 'right'
        point=np.array([{1:p[0]+9,2:p[0]-10}.get(i,281),p[1]+dy])
        line([p,point+[-2 if ha=='left' else 2,0]],INK,.66,21,halo=1.72)
        label(point,name,8.05,ha=ha,halo=2.2,c='#111e29')
    for i,p in positions.items():
        a=mark(p,i<=2,6.9 if i<=2 else (4.7 if 3<=i<=6 else 5.7))
        coords=a.get_xydata()[0]
        assert np.max(np.abs(unmap(coords)-sites[i]))<1e-10
        marker_log[i]={'a':coords.tolist()}

def hypsometry():
    x,y,width,h=471.,37.,8.,102.
    label((481,25),"Elevation (km)",7.55,c=SLATE)
    count=300
    z=np.linspace(3500,-4000,count,endpoint=False)-12.5
    colors=geo.rgb(z,geo.LAND)
    colors[z<0]=geo.rgb(z[z<0],geo.OCEAN)
    for i,c in enumerate(colors):
        # Overlap adjacent fills to prevent antialiasing seams in PDF viewers.
        ax.add_patch(Rectangle((x,y+h*i/count),width,h*(1-i/count),fc=c/255,ec='none'))
    ax.add_patch(Rectangle((x,y),width,h,fc='none',ec=SLATE,lw=.48))
    for v in [3,2,1,0,-1,-2,-3,-4]:
        yy=y+h*(3.5-v)/7.5
        line([(x+width,yy),(x+width+2.5,yy)],SLATE,.55)
        label((x+width+5,yy),str(v).replace('-','−'),7.55,ha='left',c=SLATE)

def legend():
    line([(6,393),(510,393)],'#A7BAC4',.65)
    label((8,406),'Detrital zircon samples',9.1,bold=True,ha='left')
    for y,s,b in [(421,'Northern NCC margin (4)',True),(434,'Songliao Basin (11)',False)]:
        mark((19,y),b,6)
        label((35,y),s,8.0,ha='left')
    label((8,451),'Tectonic setting',9.1,bold=True,ha='left')
    for y,s in [(464,'Cretaceous basin'),(476,'Fault (certain)'),(488,'Suture (approximate)'),
                (500,'Thrust at suture'),(512,'Sinistral slip'),(524,'Palaeo-Pacific plate motion')]:
        label((35,y),s,7.85,ha='left')
    ax.add_patch(Rectangle((10,460.8),18,6.4,fc=to_rgba(LILAC,.7),ec=PURPLE,lw=.72))
    line([(8,476),(30,476)],FAULT,1.38)
    line([(8,488),(30,488)],FAULT,1.38,ls=(0,(6,3)))
    poly([(15.5,503),(19,496.5),(22.5,503)],FAULT)
    upper=arrow((26,510),(9,510),legend=True)
    lower=arrow((12,514),(29,514),legend=True)
    arrow((10,524),(28,524),plate=True,legend=True)
    return upper,lower

def detail(sites,panel,title,box,center,width,xt,yt,bar):
    x,y,w,h=box
    label((x-1,406),f'({panel})  {title}',9.1,ha='left',bold=True)
    def pos(lon,lat):
        east,north=geo.local(lon,lat,*center)
        return np.array([x+w/2+east*w/width,y+h/2-north*w/width])
    rect=Rectangle((x,y),w,h,edgecolor=SLATE,facecolor='#f4f7f7',lw=.65,zorder=1)
    ax.add_patch(rect)
    for tick in xt:
        u=pos(tick,center[1])[0]
        line([(u,y),(u,y+h)],'#b8c8ce',.45,2,(0,(3,3)))
        line([(u,y+h),(u,y+h+2.5)],SLATE)
        label((u,y+h+9.5),f'{tick:.1f}°E' if panel=='b' else f'{tick:.3f}°E',7.5)
    for tick in yt:
        v=pos(center[0],tick)[1]
        line([(x,v),(x+w,v)],'#b8c8ce',.45,2,(0,(3,3)))
        line([(x-2.5,v),(x,v)],SLATE)
        label((x-5,v),f'{tick:.2f}°N' if panel=='b' else f'{tick:.3f}°N',7.5,ha='right')
    pts={i:pos(*sites[i]) for i in range(3 if panel=='b' else 4,7)}
    if panel=='b':
        labels={3:(3,15,'SL0929'),6:(-9,-15,'SL0930–32 (c)')}
    else:
        labels={i:(0,-15 if i!=5 else 15,'SL09'+str(i+26)) for i in pts}
    for i,(dx,dy,s) in labels.items():
        point=pts[i]
        target=point+[dx,dy]
        line([point,target+[0,-np.sign(dy)*6]],SLATE,.65,12)
        label(target,s,8,halo=1.8)
    for i,point in pts.items():
        assert x+4 < point[0] < x+w-4 and y+4 < point[1] < y+h-4
        a=mark(point,False,5.75)
        marker_log[i][panel]=a.get_xydata()[0].tolist()
    length,caption=bar
    a=x+9
    b=a+length*w/width
    v=y+h-10
    line([(a,v-2.5),(a,v),(b,v),(b,v-2.5)],INK,.92)
    label((b+4,v-1.2),caption,7.5,ha='left')
    separations={f'{i}-{j}':float(np.linalg.norm(pts[i]-pts[j])*1000*width/w)
                 for i,j in combinations(pts,2)}
    return {'separations_m_from_compiled_coordinates':separations,'origin_lon_lat':center,'width_km':width,'box_pt':box,'scale_bar_km':length}

def inspect_text(audit):
    """Use the actual orientation of each type box, not its bounding square."""
    fig.canvas.draw()
    r=fig.canvas.get_renderer()
    items=[]
    for txt in texts:
        angle=txt.get_rotation()
        x,y=txt.get_position()
        txt.set_rotation(0)
        box=txt.get_window_extent(r)
        txt.set_rotation(angle)
        q=ax.transData.inverted().transform([[box.x0,box.y1],[box.x1,box.y0]])
        lo,hi=q[0]-.45,q[1]+.45
        corners=np.array([lo,[hi[0],lo[1]],hi,[lo[0],hi[1]],lo])
        q=(corners-[x,y])@np.array([offset(angle),offset(angle-90)])+[x,y]
        items.append((txt.get_text(),MP(q,closed=True)))
    hits=[(a,b) for (a,p),(b,q) in combinations(items,2) if p.intersects_path(q)]
    clips=[a for a,q in items if np.min(q.vertices)<1 or np.any(q.vertices.max(axis=0)>[W-1,H-1])]
    obstacles={k:MP(rec['page_xy_pt']) for k,rec in audit.items()}
    for i,ar in enumerate(obj for obj in ax.patches if isinstance(obj,FancyArrowPatch)):
        # CLOSEPOLY carries a dummy coordinate. Use actual segments.
        shaft,head=ar.get_path().to_polygons(closed_only=False)
        obstacles[f'arrow {i+1} head']=MP(head)
        obstacles[f'arrow {i+1} shaft']=MP(shaft)
    for i,loc in marker_log.items():
        for panel,point in loc.items():
            rx=4.6 if i<3 else 4.05
            rect=np.array([[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]])*rx+point
            obstacles[f'{panel} site {i}']=MP(rect,closed=True)
    for k in ('Songliao','Hailar','Erlian','MOS barb','Solonker barb'):
        v=obstacles[k].vertices
        obstacles[k]=MP(np.vstack([v,v[0]]))
    conflicts=[(s,k) for s,box in items for k,ob in obstacles.items()
           if box.intersects_path(ob,filled=False) or box.contains_points(ob.vertices).any()]
    return dict(text_objects=len(items),min_size_pt=min(t.get_fontsize() for t in texts),
                text_intersections=hits,outside_print_margin=clips,overlays_tested=len(obstacles),
                text_overlays=conflicts,padding_pt=.45)

def run(out,cache):
    inputs,rows,sites,frozen=sources(cache)
    g=dict(frozen,arrows=map_arrows(frozen['arrows']))
    dem=geo.read_dem(cache)
    contours=geo.coastline(dem)
    qc=geo.registration(dem,contours,sites,cache)
    raster=geo.projected_image(dem)
    new_page()
    relief(raster,contours,cache)
    audit=overlays(g)
    names()
    samples(sites)
    label((8,12),'(a)',10.5,bold=True,ha='left')
    hypsometry()
    icon=legend()
    kinematics=check_kinematics(frozen['arrows'],audit,icon)
    detail_logs={}
    detail_logs['b']=detail(sites,'b','Southern Songliao',(197,419,133,93),
        (124.595,43.089),29.5,[124.5,124.6,124.7],[43.05,43.10,43.15],(5,'5 km'))
    detail_logs['c']=detail(sites,'c','SL0930–SL0932',(377,419,133,93),
        (124.6965,43.100),1.48,[124.692,124.700],[43.098,43.10,43.102],(.25,'250 m'))
    layout=inspect_text(audit)
    print(layout,flush=True)
    pdf=out/(STEM+'.pdf')
    png=out/(STEM+'.png')
    fig.savefig(pdf,dpi=480,metadata={'Title':'Tectonic setting and sample locations in Northeast Asia',
           'Creator':'Matplotlib','CreationDate':None,'ModDate':None,'Author':None,
           'Subject':'Present-day relief from NOAA NCEI ETOPO 2022. Lakes from Natural Earth.'})
    plt.close(fig)
    subprocess.run(['pdftoppm','-singlefile','-png','-r','300',str(pdf),str(png.with_suffix(''))],check=True)
    im=Image.open(png).convert('RGB')
    assert im.size==(2150,2217)
    # Check centre colours in the rendered PDF proof, independently of artists.
    spot=[]
    for site,panels in marker_log.items():
        target=np.array(mpl.colors.to_rgb(MAGENTA if site<=2 else CHARCOAL))*255
        for panel,point in panels.items():
            px=np.floor(np.asarray(point)*300/72).astype(int)
            val=im.getpixel(tuple(px))
            # At regional scale one circle can overlap the rim of its neighbour.
            if not ((panel=='a' and site in (3,4,5)) or (panel=='b' and site in (4,5))):
                assert np.max(np.abs(target-val))<4,(site,panel,val)
            spot.append(dict(site=site,panel=panel,pixel=px.tolist(),rgb=val))
    layout['rendered_centres']=spot
    im.save(png,dpi=(300,300))
    checks=dict(inputs=inputs,sources_json_sha256=sha(DATA/'sources.json'),projection={'method':'Lambert conformal conic, WGS 84 (km)',
        'lon_0':120,'lat_0':46.5,'standard_parallels':[40,52],'extent_WESN':g['extent'],
        'page_origin':'upper left, pt, x right, y down','pts_per_map_km':K,
        'main_map_xywh_pt':[23,TOP,470,BOTTOM-TOP],'detail_maps_enu':detail_logs},
        comparison=dict(samples="Exact coordinates from the sample table. The earlier PDF used rounded positions and a mean for SL0930 to SL0932.",
             basins="All three original smoothed outlines, without changes to their control points.",
             structures="Original traces and certainty. The old PDF simplified Tanlu at export. This rendering keeps its 128 source points.",
             kinematics="The only intentional departure from the frozen tectonic arrows is reversal of the two Tanlu arrows at their original endpoints. The NW wall moves SW and the SE wall moves NE, indicating sinistral slip. The upper legend arrow points left and the lower one right. The Palaeo-Pacific arrow and both thrust teeth are unchanged.",
             check_scope="The geometry snapshot describes the original map. Tectonics and rendered feature checks describe the relief map. Tanlu arrow keys give the direction of motion in each version.",
             paleoflow_arrows=0,reference_coast="The schematic land polygon is superseded by georeferenced relief."),
        samples=rows,sites={i:dict(lon_lat=p,ids=[s['sample'] for s in rows if s['site']==i],
            glyph='square' if i<=2 else 'circle',panel_positions_pt=marker_log[i]) for i,p in sites.items()},
        count=dict(samples=len(rows),pairs=len(sites),NCC=4,Songliao=11,grains=sum(t['n'] for t in rows)),
        archived_display_groups=g['original_marker_groups'],
        main_labels={"05FW007/8":[1],"100821-1/3":[2],"SL0929–32 (b)":[3,4,5,6],
                     "S12518/9":[7],"S12650/1":[8],"S12652":[9],"S12653":[10],"S12654":[11]},
        tectonics={k:v for k,v in g.items() if k not in ['original_marker_groups','extent']},
        kinematic_checks=kinematics,rendered_feature_checks=audit,registration=qc,layout=layout,
        code_hashes={p.name:sha(p) for p in sorted(ROOT.glob('*.py'))},
        outputs={p.name:sha(p) for p in [pdf,png]},png_pixels=im.size,png_dpi=300,
        render_environment={'python':sys.version.split()[0],'matplotlib':mpl.__version__,'numpy':np.__version__,
                'scipy':scipy.__version__,'Pillow':PIL.__version__,'contourpy':contourpy.__version__,
                'pdftoppm':subprocess.run(['pdftoppm','-v'],capture_output=True,text=True,check=True).stderr.splitlines()[0]})
    (out/'data_fidelity_fig1.json').write_text(json.dumps(checks,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    if layout['text_intersections'] or layout['outside_print_margin'] or layout['text_overlays']:
        raise SystemExit("Layout check failed. Inspect the rendered map.")
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    cache_argument(ap)
    ap.add_argument('--output-dir',type=Path,required=True,help='Directory for the PDF, PNG and map checks')
    args=ap.parse_args()
    if not shutil.which("pdftoppm"):
        ap.error("Install Poppler and make pdftoppm available on PATH.")
    out=args.output_dir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if any((out/f).is_symlink() or (out/f).exists() for f in [STEM+'.png',STEM+'.pdf','data_fidelity_fig1.json']):
        ap.error('Output already exists. Choose a fresh directory.')
    run(out,args.cache_dir.resolve())
