"""WGS 84 plan view and NOAA ETOPO 2022 surface relief. All map units are km."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from zipfile import ZipFile
from struct import unpack_from
import contourpy

A=6378.137
F=1/298.257223563
E=np.sqrt(2*F-F**2)
rad=np.deg2rad
deg=np.rad2deg

# Ellipsoidal Lambert conformal conic, 2SP. The same inverse maps every
# projected output pixel centre into a source cell-centred geographic grid.
def m(phi):
    return np.cos(phi)/np.sqrt(1-(E*np.sin(phi))**2)
def t(phi):
    u=E*np.sin(phi)
    return np.tan(np.pi/4-phi/2)*((1+u)/(1-u))**(E/2)
p1,p2=rad([40,52])
N=np.log(m(p1)/m(p2))/np.log(t(p1)/t(p2))
C=A*m(p1)/(N*t(p1)**N)
rho0=C*t(rad(46.5))**N
def forward(lon,lat):
    theta=N*rad(np.asarray(lon)-120)
    rho=C*t(rad(lat))**N
    return rho*np.sin(theta),rho0-rho*np.cos(theta)
def xy(p):
    return np.column_stack(forward(*np.asarray(p).T))
def inverse(x,y):
    theta=np.arctan2(x,rho0-y)
    u=(np.hypot(x,rho0-y)/C)**(1/N)
    phi=np.pi/2-2*np.arctan(u)
    for i in range(5):
        es=E*np.sin(phi)
        phi=np.pi/2-2*np.arctan(u*((1-es)/(1+es))**(E/2))
    return 120+deg(theta)/N,deg(phi)
def scale(lat):
    phi=rad(lat)
    return N*C*t(phi)**N/(A*m(phi))
def extent():
    lon=np.linspace(105,135,601)
    bottom=np.column_stack(forward(lon,38))
    top=np.column_stack(forward(lon[::-1],55))
    return np.vstack([bottom,top,bottom[:1]])
BORDER=extent()
X,Y=BORDER.min(axis=0)
X1,Y1=BORDER.max(axis=0)
W,H=X1-X,Y1-Y
def local(lon,lat,lon0,lat0):
    """Local, north-up tangent plane in km on the ellipsoid, height zero."""
    lam,phi=rad(np.asarray(lon)-lon0),rad(lat)
    s,c=np.sin(phi),np.cos(phi)
    n=A/np.sqrt(1-E**2*s**2)
    c0,s0=np.cos(rad(lat0)),np.sin(rad(lat0))
    n0=A/np.sqrt(1-E**2*s0**2)
    return n*c*np.sin(lam), (n*s-n0*s0)*(1-E**2)*c0-(n*c*np.cos(lam)-n0*c0)*s0

def features(layer, cache):
    """Read only 2-D ESRI polyline/polygon parts, preserving ring order."""
    stem='ne_10m_'+layer
    with ZipFile(cache/(stem+'.zip')) as z:
        assert b'WGS_1984' in z.read(stem+'.prj')
        buf=z.read(stem+'.shp')
    kind=3 if layer=='coastline' else 5
    assert unpack_from('<i',buf,32)[0]==kind
    offset=100
    while offset<len(buf):
        size=unpack_from('>i',buf,offset+4)[0]*2
        k=offset+8
        offset=k+size
        typ,west,south,east,north,nparts,count=unpack_from('<i4d2i',buf,k)
        assert typ==kind
        if east<105 or west>135 or north<38 or south>55: continue
        parts=np.frombuffer(buf,'<i4',nparts,k+44)
        pts=np.frombuffer(buf,'<f8',count*2,k+44+4*nparts).reshape(-1,2)
        yield from np.split(pts,parts[1:])
    assert offset==len(buf)

def read_dem(cache):
    a=np.empty((4080,7200),dtype='f4')
    for north in (60,45):
        for west in (105,120):
            path=cache/f'ETOPO_2022_v1_15s_N{north}E{west}_surface.tif'
            with Image.open(path) as im:
                keys=im.tag_v2
                assert im.mode=='F' and im.size==(3600,3600)
                assert keys[33922]==(0,0,0,west,north,0)
                assert keys[33550][:2]==(1/240,1/240)
                geo={i:v for i,_,_,v in np.array(keys[34735][4:]).reshape(-1,4)}
                assert (geo[1025],geo[2048],geo[4096])==(1,4326,3855)
                x=(west-105)*240
                j=max(55-north,0)*240
                k=max(north-55,0)*240
                n=min(3600-k,len(a)-j)
                a[j:j+n,x:x+3600]=np.asarray(im)[k:k+n]
    assert np.isfinite(a).all() and a.min()>-10000 and a.max()<9000
    return a

def rc(lon,lat):
    return (55-np.asarray(lat))*240-.5,(np.asarray(lon)-105)*240-.5
def coastline(dem):
    # Trace the zero level at full resolution. This avoids drawing two
    # different coastlines in places where the generalised data disagree.
    cg=contourpy.contour_generator(x=105+(np.arange(7200)+.5)/240,
           y=55-(np.arange(4080)+.5)/240,z=dem)
    return cg.lines(0.)
def registration(dem,lines,sites,cache):
    coast=np.concatenate(list(features('coastline',cache)))
    u,v=coast.T
    coast=coast[(105<=u)&(u<=135)&(38<=v)&(v<=55)]
    # Nearest contour vertex is an upper bound on distance to the polyline.
    zero=np.concatenate(lines)
    tree=cKDTree(xy(zero))
    dist,nearest=tree.query(xy(coast))
    shifted=[]
    for dx,dy in [(-.1,0),(.1,0),(0,-.1),(0,.1)]:
        shifted.append(float(np.median(tree.query(xy(coast+[dx,dy]))[0])))
    assert np.median(dist)<1.8 and np.median(dist)<min(shifted)
    def value(p):
        r,c=rc(*p)
        return round(float(dem[round(r),round(c)]),2)
    controls=[(121,39),(122,38.5),(133,40),(127,39),(125,43)]
    values=[value(p) for p in controls]
    assert min(values[3:])>0>max(values[:3])
    heights={i:value(p) for i,p in sites.items()}
    assert min(heights.values())>0
    lat=np.linspace(38,55,101)
    lon,lat_mesh=np.meshgrid(np.linspace(105,135,151),lat)
    lon2,lat2=inverse(*forward(lon,lat_mesh))
    err=float(np.max(np.abs([lon-lon2,lat_mesh-lat2])))
    assert err<1e-10 and np.allclose(scale([40,52]),1)
    return dict(dem_shape=list(dem.shape),min_max_metres=[float(dem.min()),float(dem.max())],
         site_cell_metres=heights,control_lon_lat_m=[[*k,v] for k,v in zip(controls,values)],
         coastline_check="Natural Earth vertices to nearest ETOPO zero-contour vertex, projected km",
         largest_separation_NE_lon_lat=coast[dist.argmax()].tolist(),
         nearest_zero_vertex_lon_lat=zero[nearest[dist.argmax()]].tolist(),
         coastline_vertices=len(coast),distance_km_p50_p90_p95_max=np.percentile(dist,[50,90,95,100]).tolist(),
         median_km_if_shifted_0p1_degree_W_E_S_N=shifted,
         lcc_round_trip_max_deg=err,lcc_scale_range=[float(scale(lat).min()),float(scale(lat).max())])

LAND=[(0,'#e5efdc'),(180,'#d4e5c9'),(450,'#e0e3bf'),(900,'#e8dbbc'),
      (1400,'#d9c29d'),(2100,'#c3a88d'),(3200,'#e5d7c9'),(4200,'#fffdf8')]
OCEAN=[(-4000,'#608da9'),(-2600,'#8fb5ce'),(-800,'#adcfe1'),(-120,'#bfdee9'),(0,'#cbe6ef')]
def rgb(z,stops):
    knots,colors=zip(*stops)
    table=[list(bytes.fromhex(c[1:])) for c in colors]
    return np.stack([np.interp(z,knots,ch) for ch in zip(*table)],axis=-1).astype('f4')
def shade(z,km):
    # Multiscale, NW-lit local normals. Differencing in projected metres
    # accounts for meridian convergence and real E-W cell width.
    def light(smoothed,ex):
        dy,dx=np.gradient(smoothed,1000*km/ex)
        slope=np.sqrt(1+dx*dx+dy*dy)
        sun=rad(38)
        return ((dx+dy)*np.cos(sun)/np.sqrt(2)+np.sin(sun))/slope-np.sin(sun)
    sharp=light(z,3.4)
    broad=light(gaussian_filter(z,2.4),6.5)
    return np.clip(sharp*87+broad*60,-87,65)
def projected_image(dem,nx=3072):
    ny=round(nx*H/W)
    km=W/nx
    x=X+(np.arange(nx)+.5)*km
    z=np.empty((ny,nx),dtype='f4')
    # Slight low-pass filtering before shrinking, never modify the source.
    low=gaussian_filter(dem,(.67,.93))
    for j in range(0,ny,96):
        y=Y1-(np.arange(j,min(ny,j+96))+.5)[:,None]*H/ny
        ll=inverse(x[None,:],y)
        z[j:j+len(y)]=map_coordinates(low,rc(*ll),order=1,mode='nearest')
    result=np.empty(z.shape+(3,),dtype='uint8')
    lum=shade(z,km)
    for start in range(0,ny,200):
        sl=slice(start,start+200)
        zz=z[sl]
        colors=rgb(zz,LAND)
        sea=zz<0
        colors[sea]=rgb(zz[sea],OCEAN)
        result[sl]=np.clip(colors+lum[sl,...,None],0,255).round().astype('uint8')
    return result
