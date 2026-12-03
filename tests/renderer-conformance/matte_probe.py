"""Generate and verify a dark-box transfer reference. Requires Python 3 + NumPy."""
import argparse
import base64
import json
from pathlib import Path
import math
import numpy as np

# A patch + a separate rectangular emitter, both front faces point into the gap.
PATCH = np.array([[-.5,-.5,0],[.5,-.5,0],[.5,.5,0],[-.5,.5,0]], dtype='<f4')
EMITTER = np.array([[.8,-.45,1],[.8,.45,1],[1.4,.45,1],[1.4,-.45,1]], dtype='<f4')
FACES = np.array([[0,1,2],[0,2,3]],dtype='<u2')
CAMERA = (0,0,3)
RHO = .5
FOV = math.degrees(2*math.atan(24/(2*50)))
SIZE = 65

def write_gltf(out, strength):
    blob = bytearray()
    g = dict(asset={'version':'2.0'}, scene=0, scenes=[{'nodes':[0,1]}],
             nodes=[{'mesh':0}, {'mesh':1}], meshes=[], materials=[], accessors=[], bufferViews=[],
             extensionsUsed=['KHR_materials_emissive_strength','KHR_materials_ior'])
    def add(values, kind, component, target, **extra):
        off = len(blob)
        blob.extend(values.tobytes())
        g['bufferViews'].append(dict(buffer=0, byteOffset=off, byteLength=len(blob)-off,
                                     target=target))
        blob.extend(bytes((-len(blob))%4))
        g['accessors'].append(dict(bufferView=len(g['bufferViews'])-1, componentType=component,
                                    count=len(values), type=kind, **extra))
        return len(g['accessors'])-1
    for i,(points,name) in enumerate(((PATCH,'calibrated matte tile'),(EMITTER,'gauged emitter'))):
        n=np.cross(points[1]-points[0],points[2]-points[0])
        n=np.tile(n/np.linalg.norm(n),(4,1)).astype('<f4')
        a=add(points,'VEC3',5126,34962,min=points.min(0).tolist(),max=points.max(0).tolist())
        b=add(n,'VEC3',5126,34962)
        j=add(FACES.flatten(),'SCALAR',5123,34963)
        mat=dict(name=name, pbrMetallicRoughness=dict(baseColorFactor=[RHO if i==0 else 0.]*3+[1.],
                                             roughnessFactor=1.,metallicFactor=0.),
                 extensions={'KHR_materials_ior':{'ior':1.5 if i==0 else 1.0}})
        if i==1:
            mat.update(emissiveFactor=[1.,1.,1.])
            mat['extensions']['KHR_materials_emissive_strength']={'emissiveStrength':strength}
        g['materials'].append(mat)
        g['meshes'].append(dict(primitives=[dict(attributes={'POSITION':a,'NORMAL':b},
                                               indices=j, material=i, mode=4)]))
    g['buffers']=[dict(byteLength=len(blob),uri='data:application/octet-stream;base64,'+base64.b64encode(blob).decode())]
    out.write_text(json.dumps(g,indent=2)+'\n')

def oracle(order, strength, patch_x=0., patch_y=0.):
    # Deterministic Gauss-Legendre area integration, not Monte Carlo and no renderer code.
    # Camera, patch and emitter coordinates are in metres; results in relative radiance.
    u,w=np.polynomial.legendre.leggauss(order)
    x=.3*u[:,None]+1.1-patch_x
    y=.45*u[None,:]-patch_y
    d2=1+x*x+y*y
    nl=1/np.sqrt(d2)
    V=np.array([-patch_x,-patch_y,3.]);V/=np.linalg.norm(V)
    vh=np.sqrt((1+(x*V[0]+y*V[1]+V[2])*nl)/2)
    solid_angle_weight=nl/d2
    weights=.3*.45*np.outer(w,w)
    approx=RHO/math.pi*nl
    # Aether matte dielectric: no coat/no SSS; alpha=1; evaluate one light bounce.
    f0=((1.5-1)/(1.5+1))**2
    fresnel=f0+(1-f0)*(1-vh)**5
    n_v=V[2]
    smith=2*n_v*nl/(n_v+nl)
    compensation=1+f0*.62*(1-.35*nl)*(f0+(1-f0)/21)*1.85
    ggx=smith*fresnel*compensation/(4*n_v*math.pi)
    aether=(1-fresnel)*approx + ggx
    return dict(lambert=float(strength*np.sum(weights*approx*solid_angle_weight)),
                aether_direct=float(strength*np.sum(weights*aether*solid_angle_weight)))

def cybr_blackbody_rgb(order=256):
    """Linear sRGB of a unit 6500 K emitter with CYBR LIGHT's declared observer."""
    u,weights = np.polynomial.legendre.leggauss(order)
    wavelengths = 235*u+595
    def g(mu, below, above):
        return np.exp(-.5*((wavelengths-mu)*np.where(wavelengths<mu, below, above))**2)
    xyz = np.asarray([
        1.056*g(599.8,.0264,.0323)+.362*g(442,.0624,.0374)-.065*g(501.1,.049,.0382),
        .821*g(568.8,.0213,.0247)+.286*g(530.9,.0613,.0322),
        1.217*g(437,.0845,.0278)+.681*g(459,.0385,.0725),
    ])
    kelvin = 6500
    c2 = .01438776877
    blackbody = (560/wavelengths)**5 * np.expm1(c2/(560e-9*kelvin)) / np.expm1(c2/(wavelengths*1e-9*kelvin))
    white_xyz = 235*np.sum(xyz*blackbody*weights,axis=1)/106.856917101
    xyz_to_rgb = np.array([[3.2404542,-1.5371385,-.4985314],[-.9692660,1.8760108,.0415560],
                           [.0556434,-.2040259,1.0572252]])
    return xyz_to_rgb @ white_xyz


def read_pfm(path):
    with path.open('rb') as f:
        if f.readline().strip()!=b'PF': raise ValueError('Not an RGB PFM')
        width,height=map(int,f.readline().split());scale=float(f.readline())
        pixels=np.frombuffer(f.read(), dtype='<f4' if scale<0 else '>f4')
        img=(pixels.reshape(height,width,3)[::-1]*abs(scale))
        if not np.isfinite(img).all(): raise ValueError('Nonfinite radiance')
    return img

def compare(path, kind, strength):
    img=read_pfm(path)
    h,w,_=img.shape
    if h!=SIZE or w!=SIZE: raise ValueError(f'Expected {SIZE} square PFM')
    span=3*math.tan(math.radians(FOV)/2)
    # Average small symmetric footprint rather than a single noisy point.
    c=SIZE//2; r=4
    samples=img[c-r:c+r+1,c-r:c+r+1]
    geometric_kind = 'lambert' if kind == 'cybr_spectral' else kind
    geometric_value = np.mean([oracle(32,strength,2*x*span/SIZE,2*y*span/SIZE)[geometric_kind]
                               for x in range(-r,r+1) for y in range(-r,r+1)])
    expected_rgb = geometric_value*(cybr_blackbody_rgb() if kind=='cybr_spectral' else np.ones(3))
    expected = float(expected_rgb.mean())
    measured_rgb = np.mean(samples,axis=(0,1),dtype=np.float64)
    measured = float(measured_rgb.mean())
    return dict(radiance=measured, rgb_mean=measured_rgb.tolist(), expected=expected,
                expected_rgb=expected_rgb.tolist(), relative_error=(measured/expected-1 if expected else None),
                relative_rgb_error=((measured_rgb/expected_rgb-1).tolist() if expected else None),
                max_absolute=float(np.abs(img).max()))

def run_cybrlight(exe, out, spp, strength):
    from cybrlight import Camera,Scene,render
    s=Scene('matte transfer probe')
    s.environment['strength']=0
    s.camera=Camera(origin=CAMERA,target=(0,0,0),up=(0,1,0),fov=FOV)
    s.settings.max_depth=4
    diffuse=s.material(name='tile',type='diffuse',color=RHO)
    emitter=s.material(name='lamp',type='emitter',color=1,emission=strength,kelvin=6500) if strength else s.material(name='lamp',type='diffuse',color=0)
    for points,mat in ((PATCH,diffuse),(EMITTER,emitter)):
        n=np.cross(points[1]-points[0],points[2]-points[0]); n/=np.linalg.norm(n)
        s.mesh(points,FACES,mat,normals=np.tile(n,(4,1)))
    return render(s,out,executable=exe,size=(SIZE,SIZE),spp=spp,bands=8,threads=4)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['fixture','oracle','cybrlight','verify'])
    p.add_argument('path',type=Path,nargs='?'); p.add_argument('--strength',type=float,default=4)
    p.add_argument('--exe',type=Path); p.add_argument('--spp',type=int,default=1024)
    p.add_argument('--model',choices=['lambert','cybr_spectral','aether_direct'],default='cybr_spectral')
    p.add_argument('--tolerance',type=float,default=.03)
    a=p.parse_args()
    if a.action=='fixture':
        write_gltf(a.path,a.strength)
    elif a.action=='oracle':
        low=oracle(16,a.strength); high=oracle(64,a.strength)
        assert all(abs(high[k]-v)<1e-10*max(1,a.strength) for k,v in low.items())
        print(json.dumps(high,indent=2))
    elif a.action=='cybrlight':
        print(run_cybrlight(a.exe,a.path,a.spp,a.strength))
    else:
        r=compare(a.path,a.model,a.strength); print(json.dumps(r,indent=2))
        if a.strength==0:
            assert r['max_absolute']==0, 'Emitter-off render leaks light'
        else:
            assert max(map(abs,r['relative_rgb_error']))<=a.tolerance, 'Reference radiance outside tolerance'

if __name__=='__main__': main()
