"""Slope integration on the measured pupil and its identifiable component gauges."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, vstack
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import lsmr

from .native import InputError, float_value, int_value
from .sensors import gradients,ordered_lenslets


@dataclass(frozen=True)
class Geometry:
    coordinates: np.ndarray
    unit: str
    grid: np.ndarray

    @property
    def aperture(self):
        return self.grid>=0


def geometry(capture,settings):
    grid = capture.array("pupil")
    coords = capture.optional("pupil_coordinates")
    pitch = settings.get("lenslet_pitch_mm",capture.sensor.get("lenslet_pitch_mm"))
    if pitch is not None:
        pitch = float_value(pitch,"Physical pupil lenslet pitch",.0001,2000)
    if coords is not None:
        declared = capture.sensor.get("coordinate_unit","mm")
        if declared not in ("mm","lenslet pitch"):
            raise InputError("Original pupil coordinate units are not physically identified.")
        return Geometry(coords.astype(float),declared,grid)
    records = ordered_lenslets(capture)
    if pitch is None:
        return Geometry(np.asarray([(x.column,x.row) for x in records],dtype=float),"lenslet pitch",grid)
    return Geometry(pitch*np.asarray([(x.column,x.row) for x in records],dtype=float),"mm",grid)


def values_grid(capture, vector, *, invalid=np.nan):
    grid = capture.array("pupil")
    out = np.full(grid.shape,invalid,dtype=float)
    selected = grid>=0
    out[selected] = vector[grid[selected]]
    return out


@dataclass(frozen=True)
class Link:
    first: int
    second: int
    expected: float
    spread: float
    direction: tuple[float,float]

    def row(self, error=0.):
        return {"start_lenslet": self.first, "end_lenslet":self.second,
                "integral":self.expected, "integral_uncertainty":self.spread,
                "observed_direction":list(self.direction),"residual":error}


def _gradient_vector(g,identity):
    values = g.axis_values[:,identity]
    if g.units=="rad":
        return np.tan(values)
    return values


def links(pupil,g):
    output = []
    for axis in (0,1):
        grid = pupil.grid if axis==0 else pupil.grid.T
        for row,column in np.argwhere((grid[:,:-1]>=0)&(grid[:,1:]>=0)):
            a,b = int(grid[row,column]),int(grid[row,column+1])
            direction = pupil.coordinates[b]-pupil.coordinates[a]
            if not np.isfinite(direction).all() or np.linalg.norm(direction) <= 1e-12:
                raise InputError("Two neighboring observed lenslets have the same physical coordinate.")
            axes = np.abs(direction)>1e-10
            if not np.all(g.available[axes,a]&g.available[axes,b]):
                continue
            xa = _gradient_vector(g,a)[axes]
            xb = _gradient_vector(g,b)[axes]
            expected = float(np.dot((xa+xb)*.5,direction[axes]))
            err = .5*np.hypot(g.error[axes,a],g.error[axes,b])*direction[axes]
            measured_spread = float(np.sqrt(np.sum(err*err)))
            output.append(Link(a,b,expected,measured_spread,tuple(map(float,direction))))
    return tuple(output)


def component_map(edges,n):
    if not edges:
        return np.full(n,-1,dtype=int),np.asarray([],dtype=int)
    pairs = np.array([(x.first,x.second) for x in edges],dtype=int)
    seen = np.unique(pairs)
    s = coo_matrix((np.ones(len(edges)),(pairs[:,0],pairs[:,1])),shape=(n,n)).tocsr()
    count, labels = connected_components(s,directed=False)
    assigned = np.full(n,-1,dtype=int)
    kept = np.unique(labels[seen])
    assigned[seen] = np.searchsorted(kept,labels[seen])
    return assigned,seen


@dataclass(frozen=True)
class Wavefront:
    values: np.ndarray
    grid: Geometry
    groups: np.ndarray
    residuals: np.ndarray
    links: tuple
    slope_basis: str
    quantity: str
    gauge: str
    scale: float
    condition: float

    @property
    def support(self):
        return self.groups>=0

    def limits(self):
        data = self.values[self.support]
        if len(data)==0:
            return None
        return {"rms":float(np.sqrt(np.mean(data*data))),
                "max_span":float(np.ptp(data)),
                "range_is_per_component_gauge":True,
                "rough_condition":self.condition}

    def component_rows(self):
        rows = []
        for label in np.unique(self.groups[self.support]):
            chosen = self.groups==label
            values = self.values[chosen]
            rows.append({"component":int(label+1),"stations":int(chosen.sum()),
                         "lowest":float(values.min()),"highest":float(values.max()),
                         "rms":float(np.sqrt(np.mean(values**2)))})
        return rows


def _operator(edges,count,groups,seen,weights):
    identified = np.full(count,-1,dtype=int)
    identified[seen] = np.arange(len(seen))
    nd = len(edges)
    r = np.repeat(np.arange(nd),2)
    c = np.array([(identified[link.first],identified[link.second]) for link in edges]).ravel()
    w = np.column_stack([-weights,weights]).ravel()
    base = coo_matrix((w,(r,c)),shape=(nd,len(seen))).tocsr()
    local = groups[seen]
    representatives = [np.flatnonzero(local==i)[0] for i in range(int(local.max())+1)]
    rows = np.arange(len(representatives))
    extra = coo_matrix((np.ones(len(rows)),(rows,representatives)),shape=(len(rows),len(seen))).tocsr()
    return vstack((base,extra),format="csr"),base


def integrate(capture,g,settings):
    pupil = geometry(capture,settings)
    edges = links(pupil,g)
    active = len(pupil.coordinates)
    groups,seen = component_map(edges,active)
    if not len(seen):
        raise InputError("Select an original frame with adjacent, compatible slope measurements.")
    physical = pupil.unit=="mm" and g.units=="rad"
    scale = 1e6 if physical else 1.
    quantity = "nm OPD" if physical else f"{g.units} · {pupil.unit}"
    mode = settings.get("integration_weights","uniform")
    if mode not in ("uniform","inverse-uncertainty","robust"):
        raise InputError("Choose a supported wavefront weighting model.")
    weights = np.ones(len(edges))
    expected = np.array([link.expected for link in edges],dtype=float)
    if mode=="inverse-uncertainty":
        errs = np.asarray([link.spread for link in edges])
        positive = errs[errs>0]
        if len(positive):
            weights = np.minimum(4.,np.median(positive)/np.maximum(errs,np.median(positive)*.15))
    steps = 4 if mode=="robust" else 1
    for _ in range(steps):
        operator, _ = _operator(edges,active,groups,seen,weights)
        wanted = np.concatenate([expected*weights,np.zeros(operator.shape[0]-len(edges))])
        solution = lsmr(operator,wanted,atol=1e-10,btol=1e-10,maxiter=max(150,4*len(seen)))
        if solution[1] == 7:
            raise InputError("The selected pupil did not converge to a stable integration result.")
        phi = np.full(active,np.nan)
        phi[seen] = solution[0]
        residual = np.array([phi[z.second]-phi[z.first]-z.expected for z in edges])
        if steps>1:
            sigma = 1.4826*np.median(np.abs(residual-np.median(residual)))
            threshold = max(np.max(abs(expected))*1e-9,1.75*sigma,1e-14)
            weights = np.minimum(1.,np.sqrt(threshold/np.maximum(abs(residual),threshold)))
    for group in np.unique(groups[groups>=0]):
        region = groups==group
        phi[region] -= np.mean(phi[region])
    return Wavefront(phi*scale,pupil,groups,residual*scale,edges,g.basis,quantity,
                     "Independent mean zero on each connected observed pupil component",scale,float(solution[6]))


def integrate_capture(capture,settings):
    return integrate(capture,gradients(capture,settings),settings)


def circulation(capture, fit):
    shape = capture.grid
    grid = capture.array("pupil")
    results = np.full(shape,np.nan)
    known = {(link.first,link.second):link.expected*fit.scale for link in fit.links}
    for row,column in np.ndindex(shape[0]-1,shape[1]-1):
        a,b = map(int,grid[row,column:column+2])
        d,c = map(int,grid[row+1,column:column+2])
        keys = [(a,b),(b,c),(d,c),(a,d)]
        if all(pair in known for pair in keys):
            results[row,column]=known[keys[0]]+known[keys[1]]-known[keys[2]]-known[keys[3]]
    return results


def radial_polynomial(n,m,rho):
    degree = abs(m)
    work = np.zeros_like(rho)
    for k in range((n-degree)//2+1):
        numerator = math.factorial(n-k)*(-1)**k
        denominator = math.factorial(k)*math.factorial((n+degree)//2-k)*math.factorial((n-degree)//2-k)
        work += numerator/denominator*np.power(rho,n-2*k)
    return work


def modes(normalized,order):
    rho = np.linalg.norm(normalized,axis=1)
    theta = np.arctan2(normalized[:,1],normalized[:,0])
    labels = []
    fields = []
    for n in range(1,order+1):
        for m in range(-n,n+1,2):
            radial = radial_polynomial(n,m,rho)
            angular = np.sin(-m*theta) if m<0 else np.cos(m*theta)
            multiplier = math.sqrt((n+1)*(2 if m else 1))
            fields.append(multiplier*radial*angular)
            labels.append((n,m))
    return np.column_stack(fields),labels


def modal_fit(capture,g,settings):
    pupil = geometry(capture,settings)
    order = int_value(settings.get("radial_order",3),"Maximum pupil radial degree",1,8)
    all_pos = pupil.coordinates
    midpoint = (all_pos.max(axis=0)+all_pos.min(axis=0))/2
    reference_radius = .5*float(np.max(np.ptp(all_pos,axis=0)))
    radius = float_value(settings.get("pupil_radius",reference_radius),"Modal pupil radius",.0001,1e5)
    normalized = (all_pos-midpoint)/radius
    basis,labels = modes(normalized,order)
    grad_basis = np.empty((2,len(all_pos),len(labels)))
    step = 1e-4
    for idx in (0,1):
        e = np.zeros(2)
        e[idx] = step
        raised = modes(normalized+e,order)[0]
        lowered = modes(normalized-e,order)[0]
        grad_basis[idx] = (raised-lowered)/(2*step*radius)
    choose = g.available & (np.linalg.norm(normalized,axis=1)[None,:]<=1.00001)
    if np.count_nonzero(choose)<len(labels):
        raise InputError("The chosen modal order needs more measured slope components inside this pupil.")
    measured = np.tan(g.axis_values) if g.units=="rad" else g.axis_values
    fit,_,rank,singular = np.linalg.lstsq(grad_basis[choose],measured[choose],rcond=1e-8)
    scale = 1e6 if g.units=="rad" and pupil.unit=="mm" else 1.
    sampled = choose.any(axis=0)
    fitted = np.full(len(all_pos),np.nan)
    fitted[sampled] = (basis[sampled]@fit)*scale
    residual = np.full_like(measured,np.nan)
    estimate = np.einsum("asb,b->as",grad_basis,fit)
    residual[choose] = measured[choose]-estimate[choose]
    return {"coefficients": [{"radial":n,"azimuthal":m,"coefficient":float(w*scale)}
                             for (n,m),w in zip(labels,fit)],
            "residual":residual,"estimate":fitted,"rank":int(rank),
            "conditioning":float(singular[0]/singular[-1]) if singular[-1]>0 else None,
            "fit_slope_rms":float(np.sqrt(np.mean(residual[choose]**2))),
            "unit":"nm OPD" if scale!=1 else f"{g.units} · {pupil.unit}",
            "radius":radius,"radius_unit":pupil.unit,
            "gauge":"Modal piston is omitted. Model estimates are shown only where measured slopes contributed."}
